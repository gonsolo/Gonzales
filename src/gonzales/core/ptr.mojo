"""Untracked pointers: the raw device and host tables the renderer passes around."""
from max.gpu.host import DeviceBuffer

comptime Ptr[T: AnyType] = Pointer[T, MutUntrackedOrigin]


@always_inline
def untracked[T: AnyType](p: Pointer[T, _]) -> Ptr[T]:
    return p.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def typed_ptr[T: AnyType](mut buf: DeviceBuffer[DType.uint8]) -> Ptr[T]:
    """A byte buffer's memory as a T table that outlives the buffer's scope."""
    return untracked(buf.unsafe_ptr().unsafe_bitcast[T]())
