
import sys
import h5py
def dump(path):
    print("==== FILE:", path)
    with h5py.File(path, "r") as f:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                print("DSET", name, "shape=", obj.shape, "dtype=", obj.dtype)
            else:
                print("GRP", name)
        f.visititems(visitor)
dump(r"E:\seizure pred\V2_2_FULL_PACKAGE\v2_2_literature_aligned\incremental_features\chb01\chb01_03.h5")
dump(r"E:\seizure pred\V2_2_FULL_PACKAGE\features\chb01\chb01_03.h5")
print("DONE")
