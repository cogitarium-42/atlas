"""Whether a pack can be replaced: Windows renames no directory with an open file in it, and a
running ortho batch keeps `meshes.bin` mapped until it ends."""
import ctypes
import os


def open_file(pack):
    """A file of the pack that some process has open, or None."""
    if os.name != 'nt':
        return None
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.restype = ctypes.c_void_p
    kernel.CreateFileW.argtypes = (ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                   ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                   ctypes.c_void_p)
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    for folder, _, names in os.walk(pack):
        for name in names:
            path = os.path.abspath(os.path.join(folder, name))
            # Read access, shared with nobody.
            handle = kernel.CreateFileW(path, 0x80000000, 0, None, 3, 0, None)
            if handle != ctypes.c_void_p(-1).value:
                kernel.CloseHandle(handle)
            elif ctypes.get_last_error() == 32:  # ERROR_SHARING_VIOLATION
                return path
    return None


def in_use(pack):
    """Why the pack cannot be replaced now, or None."""
    path = open_file(pack)
    return path and ('%s is open in another program, such as an Atlas rendering from this pack; '
                     'close it and run this again' % path)
