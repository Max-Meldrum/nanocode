use std::alloc::Layout;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};

use nanocode_sys::alloc::{Allocation, Local, is_small};
use nanocode_sys::sim::{self, ExitKey};

use crate::rng::{FNV_OFFSET, PPM, Rng, fnv};

const THREADS: usize = 4;
const LIVE_MAX: usize = 384;
const PATTERN_WHOLE_BYTES_MAX: usize = 256;
const PATTERN_HEAD_BYTES: usize = 64;
const PATTERN_STRIDE_BYTES: usize = 251;
const ALLOCATE_PPM: u64 = 400_000;
const FREE_PPM: u64 = 300_000;
const REALLOCATE_PPM: u64 = 220_000;
const EXIT_PPM: u64 = 40_000;
const GROW_PPM: u64 = PPM / 2;
const SMALL_SIZE_PPM: u64 = 700_000;
const MEDIUM_SIZE_PPM: u64 = 930_000;
const SMALL_SIZE_BYTES_MAX: u64 = 1024;
const MEDIUM_SIZE_BYTES_MAX: u64 = 300 << 10;
const LARGE_SIZE_BYTES_MAX: u64 = 2 << 20;
const PLAIN_ALIGN_PPM: u64 = 900_000;
const PLAIN_ALIGN_BYTES: usize = 8;
const ALIGN_SHIFT_MIN: u64 = 4;
const ALIGN_SHIFT_MAX: u64 = 20;
const MUTATION_AFTER_OPS: u64 = 64;
const OVERSTATED_BYTES: usize = 1 << 20;
pub const EXITS_ARG: &str = "--alloc-exits";
const EXITS_LINE: &str = "EXITS ";
const EXIT_WAVES_MIN: u64 = 2;
const EXIT_WAVES_MAX: u64 = 6;
const EXIT_THREADS_MAX: u64 = 4;
const EXIT_OPS_MAX: u64 = 48;
const EXIT_LATE_MAX: u64 = 6;
const EXIT_IDLE_PPM: u64 = 150_000;
const EXIT_REARM_PPM: u64 = 300_000;
const EXIT_KEY_FIRST_PPM: u64 = PPM / 2;
const EXIT_MAIN_FREE_PPM: u64 = PPM / 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocMutation {
    None,
    OverstateSize,
    ForgetFree,
    Scribble,
    DropAlign,
    OversizeRequest,
    DropZero,
    ExitAfterRelease,
}

impl AllocMutation {
    const ALL: [Self; 8] = [
        Self::None,
        Self::OverstateSize,
        Self::ForgetFree,
        Self::Scribble,
        Self::DropAlign,
        Self::OversizeRequest,
        Self::DropZero,
        Self::ExitAfterRelease,
    ];

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mutation| mutation.name() == name)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::OverstateSize => "overstate_size",
            Self::ForgetFree => "forget_free",
            Self::Scribble => "scribble",
            Self::DropAlign => "drop_align",
            Self::OversizeRequest => "oversize_request",
            Self::DropZero => "drop_zero",
            Self::ExitAfterRelease => "exit_after_release",
        }
    }

    pub fn names() -> String {
        Self::ALL
            .iter()
            .skip(1)
            .map(|mutation| mutation.name())
            .collect::<Vec<_>>()
            .join("|")
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AllocStats {
    pub seeds: u64,
    pub allocations: u64,
    pub frees_local: u64,
    pub frees_remote: u64,
    pub reallocations: u64,
    pub exits: u64,
    pub adopted: u64,
    pub checkpoints: u64,
    pub thread_exits: u64,
    pub exit_allocations: u64,
}

impl AllocStats {
    pub const fn add(&mut self, other: &Self) {
        self.seeds += other.seeds;
        self.allocations += other.allocations;
        self.frees_local += other.frees_local;
        self.frees_remote += other.frees_remote;
        self.reallocations += other.reallocations;
        self.exits += other.exits;
        self.adopted += other.adopted;
        self.checkpoints += other.checkpoints;
        self.thread_exits += other.thread_exits;
        self.exit_allocations += other.exit_allocations;
    }
}

struct Block {
    allocation: Allocation,
    claimed_bytes: usize,
    tag: u64,
    thread: usize,
}

const fn expected(tag: u64, at: usize) -> u8 {
    ((tag >> ((at % 8) * 8)) as u8) ^ (at as u8)
}

fn positions(size: usize, upto: usize) -> impl Iterator<Item = usize> {
    let end = upto.min(size);
    let whole = size <= PATTERN_WHOLE_BYTES_MAX;
    let head = if whole {
        end
    } else {
        end.min(PATTERN_HEAD_BYTES)
    };
    let strides = if whole { head } else { end };
    let last = size.checked_sub(1).filter(|last| {
        !whole && *last >= head && *last < end && !last.is_multiple_of(PATTERN_STRIDE_BYTES)
    });
    (0..head)
        .chain((head.next_multiple_of(PATTERN_STRIDE_BYTES)..strides).step_by(PATTERN_STRIDE_BYTES))
        .chain(last)
}

impl Block {
    const fn small(&self) -> bool {
        is_small(self.allocation.layout())
    }

    fn fill(&mut self) {
        stamp(self.allocation.bytes_mut(), self.tag);
    }

    fn check(&self, upto: usize) -> Result<(), String> {
        self.check_written(self.allocation.layout().size(), upto)
    }

    fn check_written(&self, written_bytes: usize, upto: usize) -> Result<(), String> {
        written(self.allocation.bytes(), self.tag, written_bytes, upto)
    }
}

fn stamp(bytes: &mut [u8], tag: u64) {
    for at in positions(bytes.len(), bytes.len()) {
        bytes[at] = expected(tag, at);
    }
}

fn written(bytes: &[u8], tag: u64, written_bytes: usize, upto: usize) -> Result<(), String> {
    for at in positions(written_bytes, upto.min(bytes.len())) {
        if bytes[at] != expected(tag, at) {
            return Err(format!(
                "contents: byte {at} of a {}-byte block holds {:#04x}, written {:#04x}",
                bytes.len(),
                bytes[at],
                expected(tag, at)
            ));
        }
    }
    Ok(())
}

fn drawn_layout(rng: &mut Rng) -> Layout {
    let roll = rng.below(PPM);
    let size = if roll < SMALL_SIZE_PPM {
        rng.range(1, SMALL_SIZE_BYTES_MAX)
    } else if roll < MEDIUM_SIZE_PPM {
        rng.range(1, MEDIUM_SIZE_BYTES_MAX)
    } else {
        rng.range(1, LARGE_SIZE_BYTES_MAX)
    };
    let align = if rng.chance(PLAIN_ALIGN_PPM) {
        PLAIN_ALIGN_BYTES
    } else {
        1 << rng.range(ALIGN_SHIFT_MIN, ALIGN_SHIFT_MAX)
    };
    Layout::from_size_align(
        usize::try_from(size).expect("a simulated size fits in usize"),
        align,
    )
    .expect("a simulated layout is valid")
}

fn resized(rng: &mut Rng, size: usize) -> usize {
    if rng.chance(GROW_PPM) {
        size + 1 + rng.pick(size * 2 + PLAIN_ALIGN_BYTES)
    } else {
        1 + rng.pick(size)
    }
}

struct World {
    rng: Rng,
    locals: Vec<Local>,
    live: Vec<Block>,
    by_address: BTreeMap<usize, usize>,
    forgotten: Vec<Block>,
    rejected: Vec<Allocation>,
    mutation: AllocMutation,
    mutated: bool,
    ops_done: u64,
    stats: AllocStats,
    digest: u64,
}

pub struct Outcome {
    pub stats: AllocStats,
    pub wrong: Option<String>,
    pub shape: String,
    pub digest: u64,
}

impl World {
    fn new(seed: u64, mutation: AllocMutation) -> Self {
        Self {
            rng: Rng::derive(seed, "alloc"),
            locals: (0..THREADS).map(|_| Local::new()).collect(),
            live: Vec::new(),
            by_address: BTreeMap::new(),
            forgotten: Vec::new(),
            rejected: Vec::new(),
            mutation,
            mutated: false,
            ops_done: 0,
            stats: AllocStats {
                seeds: 1,
                ..AllocStats::default()
            },
            digest: FNV_OFFSET,
        }
    }

    fn note(&mut self, what: &str, value: u64) {
        self.digest = fnv(self.digest, what.as_bytes());
        self.digest = fnv(self.digest, &value.to_le_bytes());
    }

    fn mutation_due(&mut self, mutation: AllocMutation) -> bool {
        let due = self.mutation == mutation && !self.mutated && self.ops_done >= MUTATION_AFTER_OPS;
        if due {
            self.mutated = true;
        }
        due
    }

    fn layout(&mut self) -> Layout {
        let layout = drawn_layout(&mut self.rng);
        self.note(
            "layout",
            layout.size() as u64 ^ ((layout.align() as u64) << 32),
        );
        layout
    }

    fn placed(&self, address: usize, bytes: usize, align: usize) -> Result<(), String> {
        if !address.is_multiple_of(align) {
            return Err(format!(
                "alignment: a block aligned to {align} starts {} bytes past it",
                address % align
            ));
        }
        if let Some((&before, &index)) = self.by_address.range(..=address).next_back()
            && before + self.live[index].claimed_bytes > address
        {
            return Err(format!(
                "handed out twice: a new {bytes}-byte block overlaps a live {}-byte block",
                self.live[index].claimed_bytes
            ));
        }
        if let Some((&after, &index)) = self.by_address.range(address..).next()
            && after < address + bytes
        {
            return Err(format!(
                "handed out twice: a new {bytes}-byte block overlaps a live {}-byte block",
                self.live[index].claimed_bytes
            ));
        }
        Ok(())
    }

    fn claim(&mut self, allocation: Allocation, thread: usize, align: usize) -> Result<(), String> {
        let layout = allocation.layout();
        if let Err(message) = self.placed(allocation.address(), layout.size(), align) {
            self.rejected.push(allocation);
            return Err(message);
        }
        let claimed_bytes = if self.mutation_due(AllocMutation::OverstateSize) {
            layout.size() + OVERSTATED_BYTES
        } else {
            layout.size()
        };
        let tag = self.rng.draw();
        let mut block = Block {
            allocation,
            claimed_bytes,
            tag,
            thread,
        };
        block.fill();
        self.by_address
            .insert(block.allocation.address(), self.live.len());
        self.live.push(block);
        Ok(())
    }

    fn remove(&mut self, index: usize) -> Block {
        let block = self.live.swap_remove(index);
        self.by_address.remove(&block.allocation.address());
        if index < self.live.len() {
            self.by_address
                .insert(self.live[index].allocation.address(), index);
        }
        block
    }

    fn allocate(&mut self, thread: usize) -> Result<(), String> {
        let layout = self.layout();
        self.stats.allocations += 1;
        let requested = if self.mutation == AllocMutation::DropAlign {
            Layout::from_size_align(layout.size(), 1).expect("a smaller alignment stays valid")
        } else if self.mutation_due(AllocMutation::OversizeRequest) {
            Layout::from_size_align(isize::MAX.unsigned_abs() / 2, layout.align())
                .expect("half the address space is a valid layout")
        } else {
            layout
        };
        let zeroed = self.rng.draw().is_multiple_of(2);
        let allocated = if zeroed && self.mutation != AllocMutation::DropZero {
            self.locals[thread].allocate_zeroed(requested)
        } else {
            self.locals[thread].allocate(requested)
        };
        let Some(allocation) = allocated else {
            return Err(format!(
                "the allocator refused {} bytes aligned to {}",
                requested.size(),
                requested.align()
            ));
        };
        if zeroed {
            let bytes = allocation.bytes();
            if let Some(at) = positions(bytes.len(), bytes.len()).find(|at| bytes[*at] != 0) {
                let size = bytes.len();
                self.rejected.push(allocation);
                return Err(format!(
                    "a zeroed allocation of {size} bytes holds a nonzero byte at {at}"
                ));
            }
        }
        self.claim(allocation, thread, layout.align())
    }

    fn free(&mut self, thread: usize, index: usize) -> Result<(), String> {
        self.live[index].check(usize::MAX)?;
        let block = self.remove(index);
        if block.small() && self.mutation_due(AllocMutation::ForgetFree) {
            self.forgotten.push(block);
            return Ok(());
        }
        if block.thread == thread {
            self.stats.frees_local += 1;
        } else {
            self.stats.frees_remote += 1;
        }
        self.locals[thread].deallocate(block.allocation);
        Ok(())
    }

    fn reallocate(&mut self, thread: usize, index: usize) -> Result<(), String> {
        self.live[index].check(usize::MAX)?;
        let old = self.remove(index);
        let size = old.allocation.layout().size();
        let size_new = resized(&mut self.rng, size);
        self.note("reallocate", size_new as u64);
        self.stats.reallocations += 1;
        let tag = old.tag;
        let allocation = match self.locals[thread].reallocate(old.allocation, size_new) {
            Ok(allocation) => allocation,
            Err(allocation) => {
                self.rejected.push(allocation);
                return Err(format!(
                    "the allocator refused to resize {size} bytes to {size_new}"
                ));
            }
        };
        let moved = Block {
            allocation,
            claimed_bytes: size_new,
            tag,
            thread,
        };
        if let Err(message) = moved.check_written(size, size.min(size_new)) {
            self.rejected.push(moved.allocation);
            return Err(message);
        }
        let align = moved.allocation.layout().align();
        self.claim(moved.allocation, thread, align)
    }

    fn checkpoint(&mut self, thread: usize) -> Result<(), String> {
        self.stats.adopted += self.locals[thread].adopt_abandoned() as u64;
        self.stats.checkpoints += 1;
        let used: usize = self
            .locals
            .iter()
            .map(|local| local.census().blocks_used)
            .sum();
        let tracked = self.live.iter().filter(|block| block.small()).count();
        if used != tracked {
            return Err(format!(
                "census: the heaps hold {used} small blocks, the simulation tracks {tracked} live"
            ));
        }
        Ok(())
    }

    fn step(&mut self) -> Result<(), String> {
        let thread = self.rng.pick(THREADS);
        if !self.live.is_empty() && self.mutation_due(AllocMutation::Scribble) {
            let index = self.rng.pick(self.live.len());
            let block = &mut self.live[index];
            let wrong = !expected(block.tag, 0);
            if let Some(first) = block.allocation.bytes_mut().first_mut() {
                *first = wrong;
            }
        }
        let roll = self.rng.below(PPM);
        self.note("step", roll ^ ((thread as u64) << 40));
        let freeing = (ALLOCATE_PPM..ALLOCATE_PPM + FREE_PPM).contains(&roll);
        if self.live.len() >= LIVE_MAX || (freeing && !self.live.is_empty()) {
            let index = self.rng.pick(self.live.len());
            return self.free(thread, index);
        }
        if roll < ALLOCATE_PPM || self.live.is_empty() {
            return self.allocate(thread);
        }
        if roll < ALLOCATE_PPM + FREE_PPM + REALLOCATE_PPM {
            let index = self.rng.pick(self.live.len());
            return self.reallocate(thread, index);
        }
        if roll < ALLOCATE_PPM + FREE_PPM + REALLOCATE_PPM + EXIT_PPM {
            self.stats.exits += 1;
            self.locals[thread].abandon();
            return Ok(());
        }
        self.checkpoint(thread)
    }

    fn finish(&mut self) -> Result<(), String> {
        self.checkpoint(0)?;
        for block in &self.live {
            block.check(usize::MAX)?;
        }
        self.release();
        self.checkpoint(0)
    }

    fn release(&mut self) {
        self.by_address.clear();
        let blocks: Vec<Block> = self
            .live
            .drain(..)
            .chain(self.forgotten.drain(..))
            .collect();
        for block in blocks {
            self.locals[0].deallocate(block.allocation);
        }
        for allocation in std::mem::take(&mut self.rejected) {
            self.locals[0].deallocate(allocation);
        }
    }
}

struct Tagged {
    block: sim::Block,
    tag: u64,
}

impl Tagged {
    fn allocate(rng: &mut Rng) -> Result<Self, String> {
        let layout = drawn_layout(rng);
        let tag = rng.draw();
        let Some(mut block) = sim::Block::allocate(layout) else {
            return Err(format!(
                "the heap refused {} bytes aligned to {}",
                layout.size(),
                layout.align()
            ));
        };
        let offset = block.address() % layout.align();
        if offset != 0 {
            return Err(format!(
                "alignment: a block aligned to {} starts {offset} bytes past it",
                layout.align()
            ));
        }
        stamp(block.bytes_mut(), tag);
        Ok(Self { block, tag })
    }

    fn free(self) -> Result<(), String> {
        let size = self.block.layout().size();
        written(self.block.bytes(), self.tag, size, usize::MAX)
    }

    fn reallocate(self, rng: &mut Rng) -> Result<Self, String> {
        let size = self.block.layout().size();
        written(self.block.bytes(), self.tag, size, usize::MAX)?;
        let size_new = resized(rng, size);
        let tag = self.tag;
        let mut block = self
            .block
            .reallocate(size_new)
            .map_err(|_| format!("the heap refused to resize {size} bytes to {size_new}"))?;
        written(block.bytes(), tag, size, size.min(size_new))?;
        stamp(block.bytes_mut(), tag);
        Ok(Self { block, tag })
    }
}

static EXIT_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

type Handed = Sender<Result<Tagged, String>>;

struct Departure {
    rng: Rng,
    held: Vec<Tagged>,
    rearms: u64,
    sent: Handed,
}

impl Departure {
    fn run(&mut self) {
        if let Err(message) = self.work() {
            let _ = self.sent.send(Err(message));
        }
    }

    fn work(&mut self) -> Result<(), String> {
        for tagged in std::mem::take(&mut self.held) {
            match self.rng.below(3) {
                0 => tagged.free()?,
                1 => {
                    let moved = tagged.reallocate(&mut self.rng)?;
                    self.send(moved)?;
                }
                _ => self.send(tagged)?,
            }
        }
        for _ in 0..self.rng.below(EXIT_LATE_MAX + 1) {
            EXIT_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            let tagged = Tagged::allocate(&mut self.rng)?;
            if self.rng.chance(PPM / 2) {
                tagged.free()?;
            } else {
                self.send(tagged)?;
            }
        }
        Ok(())
    }

    fn send(&self, tagged: Tagged) -> Result<(), String> {
        self.sent
            .send(Ok(tagged))
            .map_err(|_| "the main thread stopped taking exited threads' blocks".to_owned())
    }
}

struct AtExit(Departure);

impl Drop for AtExit {
    fn drop(&mut self) {
        self.0.run();
    }
}

thread_local! {
    static AT_EXIT: RefCell<Option<AtExit>> = const { RefCell::new(None) };
}

fn arm(key: ExitKey, departure: Departure) -> Result<(), String> {
    key.arm(move || leave(key, departure))
        .map_err(|code| format!("the exit key refused its destructor ({code})"))
}

fn leave(key: ExitKey, mut departure: Departure) {
    departure.run();
    if departure.rearms == 0 {
        return;
    }
    departure.rearms -= 1;
    let sent = departure.sent.clone();
    if let Err(message) = arm(key, departure) {
        let _ = sent.send(Err(message));
    }
}

fn worker(
    seed: u64,
    inherited: Vec<Tagged>,
    key: ExitKey,
    sent: Handed,
) -> Result<Vec<Tagged>, String> {
    let mut rng = Rng::derive(seed, "alloc-exits-thread");
    let mut live = Vec::new();
    let mut held = Vec::new();
    if rng.chance(EXIT_IDLE_PPM) {
        held = inherited;
    } else {
        for tagged in inherited {
            tagged.free()?;
        }
        for _ in 0..rng.below(EXIT_OPS_MAX + 1) {
            let roll = rng.below(PPM);
            if roll < ALLOCATE_PPM || live.is_empty() {
                live.push(Tagged::allocate(&mut rng)?);
            } else if roll < ALLOCATE_PPM + FREE_PPM {
                let index = rng.pick(live.len());
                live.swap_remove(index).free()?;
            } else {
                let index = rng.pick(live.len());
                let moved = live.swap_remove(index).reallocate(&mut rng)?;
                live.push(moved);
            }
        }
    }
    let mut handed = Vec::new();
    let mut keyed = Vec::new();
    for tagged in live {
        match rng.below(3) {
            0 => handed.push(tagged),
            1 => held.push(tagged),
            _ => keyed.push(tagged),
        }
    }
    AT_EXIT.set(Some(AtExit(Departure {
        rng: Rng::derive(rng.draw(), "alloc-exits-tls"),
        held,
        rearms: 0,
        sent: sent.clone(),
    })));
    arm(
        key,
        Departure {
            rng: Rng::derive(rng.draw(), "alloc-exits-key"),
            held: keyed,
            rearms: u64::from(rng.chance(EXIT_REARM_PPM)),
            sent,
        },
    )?;
    Ok(handed)
}

fn exits(seed: u64) -> Result<String, String> {
    let mut rng = Rng::derive(seed, "alloc-exits");
    let key_first = rng.chance(EXIT_KEY_FIRST_PPM);
    if !key_first {
        Tagged::allocate(&mut rng)?.free()?;
    }
    let key = ExitKey::create().map_err(|code| format!("pthread_key_create failed with {code}"))?;
    let (sent, received) = channel();
    let mut pending: Vec<Tagged> = Vec::new();
    let mut digest = FNV_OFFSET;
    let mut threads = 0_u64;
    for _ in 0..rng.range(EXIT_WAVES_MIN, EXIT_WAVES_MAX) {
        let count = rng.range(1, EXIT_THREADS_MAX);
        let mut shares: Vec<Vec<Tagged>> = (0..count).map(|_| Vec::new()).collect();
        for tagged in pending.drain(..) {
            let share = rng.pick(shares.len());
            shares[share].push(tagged);
        }
        let handles: Vec<_> = shares
            .into_iter()
            .map(|share| {
                let (seed, sent) = (rng.draw(), sent.clone());
                std::thread::spawn(move || worker(seed, share, key, sent))
            })
            .collect();
        for handle in handles {
            threads += 1;
            let handed = handle
                .join()
                .map_err(|_| "a worker thread panicked".to_owned())??;
            pending.extend(handed);
        }
        for message in received.try_iter() {
            pending.push(message?);
        }
        pending.sort_by_key(|tagged| tagged.tag);
        let mut kept = Vec::new();
        for tagged in pending.drain(..) {
            digest = fnv(digest, &tagged.tag.to_le_bytes());
            digest = fnv(digest, &(tagged.block.layout().size() as u64).to_le_bytes());
            if rng.chance(EXIT_MAIN_FREE_PPM) {
                tagged.free()?;
            } else {
                kept.push(tagged);
            }
        }
        pending = kept;
    }
    let left = pending.len();
    for tagged in pending {
        tagged.free()?;
    }
    Ok(format!(
        "threads={threads} exit_allocations={} key_first={key_first} left={left} digest={digest:016x}",
        EXIT_ALLOCATIONS.load(Ordering::Relaxed)
    ))
}

pub fn exits_child(args: &[String]) -> ExitCode {
    let parsed = match args {
        [seed, mutation] => seed.parse::<u64>().ok().zip(AllocMutation::parse(mutation)),
        _ => None,
    };
    let Some((seed, mutation)) = parsed else {
        eprintln!("usage: nanocode-sim {EXITS_ARG} SEED MUTATION");
        return ExitCode::from(2);
    };
    if mutation == AllocMutation::ExitAfterRelease {
        sim::mutate(sim::Mutation::ExitAfterRelease);
    }
    match exits(seed) {
        Ok(summary) => {
            println!("{EXITS_LINE}{summary}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            println!("wrong: {message}");
            ExitCode::FAILURE
        }
    }
}

fn summary_count(summary: &str, name: &str) -> u64 {
    summary
        .split_whitespace()
        .find_map(|pair| pair.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
        .unwrap_or_default()
}

fn thread_exits(seed: u64, mutation: AllocMutation) -> Result<String, String> {
    let program = std::env::current_exe()
        .map_err(|error| format!("thread exits: this simulator's path: {error}"))?;
    let output = Command::new(program)
        .args([EXITS_ARG, &seed.to_string(), mutation.name()])
        .env("MallocScribble", "1")
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("thread exits: starting the child: {error}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let last = stdout
            .lines()
            .chain(stderr.lines())
            .rfind(|line| !line.trim().is_empty())
            .unwrap_or_default();
        return Err(format!("thread exits: the child {}: {last}", output.status));
    }
    stdout
        .lines()
        .find_map(|line| line.strip_prefix(EXITS_LINE))
        .map(str::to_owned)
        .ok_or_else(|| "thread exits: the child printed no summary".to_owned())
}

pub fn run_seed(seed: u64, ops: u64, mutation: AllocMutation) -> Outcome {
    let mut world = World::new(seed, mutation);
    let mut wrong = None;
    for _ in 0..ops {
        if let Err(message) = world.step() {
            wrong = Some(message);
            break;
        }
        world.ops_done += 1;
    }
    if wrong.is_none() {
        wrong = world.finish().err();
    }
    if wrong.is_none() {
        match thread_exits(seed, mutation) {
            Ok(summary) => {
                world.digest = fnv(world.digest, summary.as_bytes());
                world.stats.thread_exits += summary_count(&summary, "threads");
                world.stats.exit_allocations += summary_count(&summary, "exit_allocations");
            }
            Err(message) => wrong = Some(message),
        }
    }
    let shape = format!(
        "ops={} live={} exits={} thread_exits={}",
        world.ops_done,
        world.live.len(),
        world.stats.exits,
        world.stats.thread_exits
    );
    world.release();
    Outcome {
        stats: world.stats,
        wrong,
        shape,
        digest: world.digest,
    }
}

pub fn judge(
    seed: u64,
    ops: u64,
    mutation: AllocMutation,
    twice: bool,
    verbose: bool,
    totals: &mut AllocStats,
) -> Option<String> {
    let first = run_seed(seed, ops, mutation);
    totals.add(&first.stats);
    if verbose {
        println!("seed {seed} digest {:016x} {}", first.digest, first.shape);
    }
    if first.wrong.is_some() || !twice {
        return first
            .wrong
            .map(|message| format!("{} :: {message}", first.shape));
    }
    let second = crate::host::second_pass(|| run_seed(seed, ops, mutation));
    (second.digest != first.digest || second.wrong.is_some()).then(|| {
        format!(
            "{} :: nondeterminism: trace digest {:016x} then {:016x}",
            first.shape, first.digest, second.digest
        )
    })
}

pub fn replay(seed: u64, ops: u64, mutation: AllocMutation) -> String {
    let mut command = format!("nanocode-sim --scenario alloc --seed {seed} --ops {ops}");
    if mutation != AllocMutation::None {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: AllocMutation,
    totals: &AllocStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=alloc mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        AllocMutation::None if failed == 0 => ExitCode::SUCCESS,
        AllocMutation::None => ExitCode::FAILURE,
        _ if failed > 0 => {
            println!("MUTATION {} caught by {failed} seeds", mutation.name());
            ExitCode::SUCCESS
        }
        _ => {
            println!("MUTATION {} NOT caught", mutation.name());
            ExitCode::FAILURE
        }
    }
}
