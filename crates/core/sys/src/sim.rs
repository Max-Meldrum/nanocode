use core::alloc::{GlobalAlloc, Layout};
use core::mem::ManuallyDrop;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU8, Ordering};

use crate::alloc::Heap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    ExitAfterRelease,
}

pub const MALLOC_SCRIBBLE_FREED: u8 = 0x55;

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

pub struct Block {
    pointer: NonNull<u8>,
    layout: Layout,
}

unsafe impl Send for Block {}

impl Block {
    pub fn allocate(layout: Layout) -> Option<Self> {
        if layout.size() == 0 {
            return None;
        }
        NonNull::new(unsafe { Heap.alloc(layout) }).map(|pointer| Self { pointer, layout })
    }

    pub fn reallocate(self, bytes_new: usize) -> Result<Self, Self> {
        let Ok(layout) = Layout::from_size_align(bytes_new, self.layout.align()) else {
            return Err(self);
        };
        if bytes_new == 0 {
            return Err(self);
        }
        let block = ManuallyDrop::new(self);
        let pointer = unsafe { Heap.realloc(block.pointer.as_ptr(), block.layout, bytes_new) };
        match NonNull::new(pointer) {
            Some(pointer) => Ok(Self { pointer, layout }),
            None => Err(ManuallyDrop::into_inner(block)),
        }
    }

    pub fn address(&self) -> usize {
        self.pointer.as_ptr().addr()
    }

    pub const fn layout(&self) -> Layout {
        self.layout
    }

    pub const fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.pointer.as_ptr(), self.layout.size()) }
    }

    pub const fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.pointer.as_ptr(), self.layout.size()) }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        unsafe { Heap.dealloc(self.pointer.as_ptr(), self.layout) };
    }
}

#[cfg(unix)]
type AtExit = Box<dyn FnOnce()>;

#[cfg(unix)]
#[derive(Clone, Copy, Debug)]
pub struct ExitKey(crate::libc::pthread_key_t);

#[cfg(unix)]
impl ExitKey {
    pub fn create() -> Result<Self, crate::libc::c_int> {
        let mut key: crate::libc::pthread_key_t = 0;
        match unsafe { crate::libc::pthread_key_create(&raw mut key, Some(exit_key_ran)) } {
            0 => Ok(Self(key)),
            code => Err(code),
        }
    }

    pub fn arm(self, run: impl FnOnce() + 'static) -> Result<(), crate::libc::c_int> {
        let held = unsafe { crate::libc::pthread_getspecific(self.0) };
        if !held.is_null() {
            return Err(crate::libc::EEXIST);
        }
        let run: *mut AtExit = Box::into_raw(Box::new(Box::new(run)));
        match unsafe { crate::libc::pthread_setspecific(self.0, run.cast_const().cast()) } {
            0 => Ok(()),
            code => {
                drop(unsafe { Box::from_raw(run) });
                Err(code)
            }
        }
    }
}

#[cfg(unix)]
unsafe extern "C" fn exit_key_ran(value: *mut core::ffi::c_void) {
    let run = unsafe { Box::from_raw(value.cast::<AtExit>()) };
    run();
}
