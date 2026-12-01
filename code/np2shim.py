# aliases removed in NumPy 2 that nptyping (a pyVIA dependency through pecanpy) still reads
import numpy as np
for _old, _new in (("bool8", "bool_"), ("object0", "object_"), ("int0", "intp"), ("uint0", "uintp"),
                   ("float_", "float64"), ("complex_", "complex128"), ("unicode_", "str_"),
                   ("string_", "bytes_"), ("longfloat", "longdouble"), ("singlecomplex", "complex64"),
                   ("cfloat", "complex128"), ("clongfloat", "clongdouble"), ("longcomplex", "clongdouble"),
                   ("void0", "void"), ("bytes0", "bytes_"), ("str0", "str_")):
    if _old not in np.__dict__:
        setattr(np, _old, getattr(np, _new))
