
use core::future::poll_fn;
use core::task::{Context, Poll};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToyPacket {
    pub id: u8,
    pub value: u32,
}

pub trait PacketPool {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn get(&self, idx: usize) -> Option<&ToyPacket>;
    fn get_mut(&mut self, idx: usize) -> Option<&mut ToyPacket>;
    fn ready_for_garbage_collection(&mut self, idx: usize);
    fn collect_garbage(&mut self);
}

pub trait Workspace<const N: usize> {
    fn pin(&mut self, indices: [usize; N]);
    fn get_pin(&self) -> Option<[usize; N]>;
    fn unpin(&mut self);
}

pub trait Pacman<Dot> {
    type Output;
    fn chomp(&mut self, cx: &mut Context<'_>, dot: Dot) -> Poll<Self::Output>;
}

pub struct PoolDot<'a, P> {
    pub pool: &'a mut P,
    pub latest_idx: usize,
}

pub async fn feed<M, Dot>(pacman: &mut M, dot: Dot) -> Option<M::Output>
where
    M: Pacman<Dot>,
{
    let mut dot = Some(dot);
    poll_fn(|cx| match pacman.chomp(cx, dot.take().unwrap()) {
        Poll::Ready(out) => Poll::Ready(Some(out)),
        Poll::Pending => Poll::Ready(None),
    })
    .await
}

// ---------------------------------------------------------------------------
// `ArrayPool` implements BOTH `PacketPool` and `Workspace<N>`, keeping pinned
// indices synchronized automatically whenever `collect_garbage()` compacts slots.
// ---------------------------------------------------------------------------

pub struct ArrayPool<const CAP: usize, const N: usize> {
    slots: [Option<ToyPacket>; CAP],
    gc_flags: [bool; CAP],
    count: usize,
    pinned: Option<[usize; N]>,
}

impl<const CAP: usize, const N: usize> ArrayPool<CAP, N> {
    pub const fn new() -> Self {
        Self {
            slots: [None; CAP],
            gc_flags: [false; CAP],
            count: 0,
            pinned: None,
        }
    }

    pub fn push_rx(&mut self, pkt: ToyPacket) -> Option<usize> {
        if self.count >= CAP {
            return None;
        }
        let idx = self.count;
        self.slots[idx] = Some(pkt);
        self.gc_flags[idx] = false;
        self.count += 1;
        Some(idx)
    }

    fn is_pinned(&self, idx: usize) -> bool {
        match &self.pinned {
            Some(pins) => pins.contains(&idx),
            None => false,
        }
    }
}

impl<const CAP: usize, const N: usize> Workspace<N> for ArrayPool<CAP, N> {
    fn pin(&mut self, indices: [usize; N]) {
        self.pinned = Some(indices);
    }

    fn get_pin(&self) -> Option<[usize; N]> {
        self.pinned
    }

    fn unpin(&mut self) {
        self.pinned = None;
    }
}

impl<const CAP: usize, const N: usize> PacketPool for ArrayPool<CAP, N> {
    fn len(&self) -> usize {
        self.count
    }

    fn get(&self, idx: usize) -> Option<&ToyPacket> {
        if idx < self.count && !self.gc_flags[idx] {
            self.slots[idx].as_ref()
        } else {
            None
        }
    }

    fn get_mut(&mut self, idx: usize) -> Option<&mut ToyPacket> {
        if idx < self.count && !self.gc_flags[idx] {
            self.slots[idx].as_mut()
        } else {
            None
        }
    }

    fn ready_for_garbage_collection(&mut self, idx: usize) {
        // Never allow garbage-collecting a currently pinned packet
        if idx < self.count && !self.is_pinned(idx) {
            self.gc_flags[idx] = true;
        }
    }

    fn collect_garbage(&mut self) {
        let mut write = 0;
        for read in 0..self.count {
            if !self.gc_flags[read] {
                if write != read {
                    self.slots[write] = self.slots[read];
                    self.gc_flags[write] = false;

                    // Remap any pinned index that shifted from `read` -> `write`
                    if let Some(pins) = &mut self.pinned {
                        for p in pins.iter_mut() {
                            if *p == read {
                                *p = write;
                            }
                        }
                    }
                }
                write += 1;
            }
        }
        for clear in write..self.count {
            self.slots[clear] = None;
            self.gc_flags[clear] = false;
        }
        self.count = write;
    }
}

// ---------------------------------------------------------------------------
// Generic Solver bounded by `P: PacketPool + Workspace<N>`
// ---------------------------------------------------------------------------

pub struct ToySolver<const N: usize>;

impl<'a, P, const N: usize> Pacman<PoolDot<'a, P>> for ToySolver<N>
where
    P: PacketPool + Workspace<N>,
{
    type Output = u32;

    fn chomp(&mut self, _cx: &mut Context<'_>, dot: PoolDot<'a, P>) -> Poll<u32> {
        // Pin the latest `N` packets on the pool once `N` packets are available
        if dot.pool.get_pin().is_none() {
            if dot.pool.len() < N {
                return Poll::Pending;
            }
            let start = dot.pool.len() - N;
            dot.pool.pin(core::array::from_fn(|i| start + i));
        }

        // Read pinned indices (already remapped by `pool` even if earlier slots were GC'd!)
        let pins = dot.pool.get_pin().unwrap();
        let mut sum = 0u32;
        for idx in pins {
            if let Some(pkt) = dot.pool.get(idx) {
                sum = sum.wrapping_add(pkt.value);
            }
        }

        // Unpin, mark solved packets for GC, and compact
        dot.pool.unpin();
        for idx in pins {
            dot.pool.ready_for_garbage_collection(idx);
        }
        dot.pool.collect_garbage();

        Poll::Ready(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::pin::pin;
    use core::task::{RawWaker, RawWakerVTable, Waker};

    fn noop_waker() -> Waker {
        fn no_op(_: *const ()) {}
        fn clone(p: *const ()) -> RawWaker {
            RawWaker::new(p, &VTABLE)
        }
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, no_op, no_op, no_op);
        unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VTABLE)) }
    }

    fn block_on_once<F: core::future::Future>(fut: F) -> F::Output {
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        match pin!(fut).poll(&mut cx) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("Toy future yielded unexpectedly"),
        }
    }

    #[test]
    fn test_pool_remaps_pinned_indices_across_gc() {
        let mut pool = ArrayPool::<8, 2>::new();
        let mut solver = ToySolver;

        // Push an orphan packet at idx 0, followed by 2 pinned packets at idx 1 & 2
        let _orphan = pool.push_rx(ToyPacket { id: 0, value: 999 }).unwrap();
        let idx1 = pool.push_rx(ToyPacket { id: 1, value: 10 }).unwrap();
        let idx2 = pool.push_rx(ToyPacket { id: 2, value: 25 }).unwrap();

        // Pin, then mark orphan [0] for GC and compact -> pins auto-remap to!
        pool.pin([idx1, idx2]);
        pool.ready_for_garbage_collection(0);
        pool.collect_garbage();
        assert_eq!(pool.get_pin(), Some([0, 1]));

        // Feed the remapped pool into ToySolver -> solves 10 + 25 = 35 cleanly
        let decoded = block_on_once(feed(&mut solver, PoolDot { pool: &mut pool, latest_idx: 1 }));
        assert_eq!(decoded, Some(35));
        assert_eq!(pool.len(), 0);
    }
}
