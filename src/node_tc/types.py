from typing import Protocol, TypeVar

# Type variable T_co for the return type of __getitem__.
# covariant=True: the type is covariant, as is usual for containers.
T_co = TypeVar("T_co", covariant=True)


class SizedAndGettable(Protocol[T_co]):
    """
    Protocol for any object that supports integer indexing (__getitem__)
    and has a length (__len__).
    """

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> T_co:
        # index is usually an int; a slice would also be possible.
        # Here int is used.
        ...
