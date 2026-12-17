import sys
import json
from chunk_utils import read_inputs
from cut_chunk_common import load_data, cut_data, save_raw_data
from nucleus_overlay import apply_nucleus_competition
import os
import numpy as np

param = read_inputs(sys.argv[1])
global_param = read_inputs(os.environ['PARAM_JSON'])
bbox = param["bbox"]
boundary_flags = [0,0,0,0,0,0]

start_coord = bbox[0:3]
end_coord = bbox[3:6]

seg = load_data(os.environ['WS_PATH'], mip=global_param['AFF_RESOLUTION'], fill_missing=False)
seg_cutout = cut_data(seg, start_coord, end_coord, boundary_flags)
seg_cutout = apply_nucleus_competition(
    seg_cutout, start_coord, global_param)
if os.environ.get("ABISS_UNIT_OUTPUT") and global_param.get("NUC_COMPETITION_MANIFEST"):
    # Minted owner IDs use their own 2^26 slices, outside the leaf's native ID range.
    # Bound temporary selectors by Z depth while the cutout is still resident.
    from nucleus_overlay import NEW_ID_BASE

    slices = set()
    width = param["ac_offset"]
    for z in range(0, seg_cutout.shape[2], 16):
        slab = seg_cutout[:, :, z:z+16]
        ids = np.unique(slab[slab >= NEW_ID_BASE])
        slices.update(int(sid) // width * width for sid in ids)
    with open("owner_offsets.json", "w") as f:
        json.dump(sorted(slices), f)
save_raw_data("seg.raw", seg_cutout)


if "GT_PATH" in global_param:
    gt = load_data(os.environ['GT_PATH'], mip=global_param['AFF_RESOLUTION'], fill_missing=True, bounded=False)
    gt_cutout = cut_data(gt, start_coord, end_coord, boundary_flags)
    save_raw_data("gt.raw", gt_cutout.astype(seg.dtype))

if "CLEFT_PATH" in global_param:
    cleft = load_data(os.environ['CLEFT_PATH'], mip=global_param['AFF_RESOLUTION'], fill_missing=True, bounded=False)
    cleft_cutout = cut_data(cleft, start_coord, end_coord, boundary_flags)
    save_raw_data("cleft.raw", cleft_cutout)

#del seg_cutout
#
#aff = load_data(os.environ['AFF_PATH'],mip=int(os.environ['AFF_MIP']))
#aff_cutout = cut_data(aff, start_coord, end_coord, boundary_flags)
#idx = aff_cutout[:,:,:,0] < 0.01
#save_raw_data("mask.raw", np.squeeze(idx).astype("uint8"))

#save_data("aff.h5", aff_cutout)
#save_data("seg.h5", seg_cutout)
