# SPDX-License-Identifier: Apache-2.0

"""Give glibc an ENOSYS fallback for clone3 under older AArch64 Docker profiles."""

import ctypes
import errno
import os
import platform
import sys

PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_ALLOW = 0x7FFF0000
AUDIT_ARCH_AARCH64 = 0xC00000B7
SYS_CLONE3 = 435
BPF_LOAD_WORD = 0x20
BPF_JUMP_EQ = 0x15
BPF_RETURN = 0x06
SYSCALL_OFFSET = 0
ARCH_OFFSET = 4


class SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_ushort),
        ("jt", ctypes.c_ubyte),
        ("jf", ctypes.c_ubyte),
        ("k", ctypes.c_uint32),
    ]


class SockFprog(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("filter", ctypes.POINTER(SockFilter))]


def main() -> None:
    command = sys.argv[1:]
    if not command or platform.system() != "Linux" or platform.machine() != "aarch64":
        sys.exit("Usage on AArch64 Linux: python3 clone3_fallback.py COMMAND [ARG ...]")

    # Return ENOSYS for clone3. Other calls remain subject to Docker's filter.
    instructions = (SockFilter * 6)(
        (BPF_LOAD_WORD, 0, 0, ARCH_OFFSET),
        (BPF_JUMP_EQ, 0, 3, AUDIT_ARCH_AARCH64),
        (BPF_LOAD_WORD, 0, 0, SYSCALL_OFFSET),
        (BPF_JUMP_EQ, 0, 1, SYS_CLONE3),
        (BPF_RETURN, 0, 0, SECCOMP_RET_ERRNO | errno.ENOSYS),
        (BPF_RETURN, 0, 0, SECCOMP_RET_ALLOW),
    )
    filter_program = SockFprog(len(instructions), instructions)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
    libc.prctl.restype = ctypes.c_int
    for option, argument, pointer in (
        (PR_SET_NO_NEW_PRIVS, 1, 0),
        (PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(filter_program)),
    ):
        if libc.prctl(option, argument, pointer, 0, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))

    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
