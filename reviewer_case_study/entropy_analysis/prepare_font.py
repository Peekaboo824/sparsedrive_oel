"""Extract official corefonts Times archive locally with the system libarchive.
Download (kept local): https://downloads.sourceforge.net/corefonts/times32.exe
No installation or modification of system fonts.
"""
from common import *
import ctypes as C
import ctypes.util

def main():
    folder=OUT/'fonts'
    data=(folder/'times32.exe').read_bytes()
    offset=data.index(b'MSCF' + bytes(4))
    cabinet=folder/'times.cab'
    cabinet.write_bytes(data[offset:])
    lib=C.CDLL(ctypes.util.find_library('archive'))
    lib.archive_read_new.restype=C.c_void_p
    for name in ['archive_read_support_format_all','archive_read_support_filter_all','archive_read_free']:
        getattr(lib,name).argtypes=[C.c_void_p]
    lib.archive_read_open_filename.argtypes=[C.c_void_p,C.c_char_p,C.c_size_t]
    lib.archive_read_next_header.argtypes=[C.c_void_p,C.POINTER(C.c_void_p)]
    lib.archive_entry_pathname.argtypes=[C.c_void_p];lib.archive_entry_pathname.restype=C.c_char_p
    lib.archive_entry_size.argtypes=[C.c_void_p];lib.archive_entry_size.restype=C.c_int64
    lib.archive_read_data.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t];lib.archive_read_data.restype=C.c_ssize_t
    lib.archive_error_string.argtypes=[C.c_void_p];lib.archive_error_string.restype=C.c_char_p
    archive=lib.archive_read_new()
    lib.archive_read_support_format_all(archive);lib.archive_read_support_filter_all(archive)
    assert lib.archive_read_open_filename(archive,str(cabinet).encode(),10240)==0
    files=[]
    while True:
        entry=C.c_void_p()
        rc=lib.archive_read_next_header(archive,C.byref(entry))
        if rc==1:break
        if rc!=0:raise RuntimeError(lib.archive_error_string(archive))
        name=Path(lib.archive_entry_pathname(entry).decode()).name
        length=lib.archive_entry_size(entry)
        buffer=C.create_string_buffer(length)
        got=lib.archive_read_data(archive,buffer,length)
        assert got==length,(name,got,length)
        path=folder/name
        assert not path.exists()
        path.write_bytes(buffer.raw)
        files.append(record(path))
    lib.archive_read_free(archive)
    write_json(folder/'provenance.json',dict(url='https://downloads.sourceforge.net/corefonts/times32.exe',
               installer=record(folder/'times32.exe'),files=files))
    print([p['path'] for p in files])

if __name__=='__main__':main()
