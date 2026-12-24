import numpy as np
import nibabel as nib
import nrrd
from pathlib import Path
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt


def get_spacing_from_nrrd_header(header, ndim):
    """
    Physical voxel spacing (mm) of each array axis, read from the reference
    mask (NRRD) metadata. Returned in the same axis order as the array from
    nrrd.read().
    """
    directions = header.get('space directions')
    if directions is not None:
        spacing = []
        for vec in directions:
            if vec is None:
                continue
            vec = np.asarray(vec, dtype=float)
            if np.any(np.isnan(vec)):
                continue  # non-spatial axis
            spacing.append(float(np.linalg.norm(vec)))
    elif header.get('spacings') is not None:
        spacing = [float(s) for s in header['spacings'] if not np.isnan(float(s))]
    else:
        raise ValueError('Voxel spacing not found in NRRD header')

    if len(spacing) != ndim:
        raise ValueError(f'Spacing has {len(spacing)} axes but mask has {ndim}')
    if any(s <= 0 for s in spacing):
        raise ValueError(f'Invalid voxel spacing: {spacing}')

    return tuple(spacing)


def compute_hd95(mask1, mask2, spacing):
    """
    95th percentile Hausdorff distance (HD95) between two binary masks, in mm.

    HD95 is the 95th percentile of the pooled bidirectional Euclidean
    distances between the two mask surfaces. Distances are computed in
    physical units using the voxel spacing (mm) of each array axis.
    """
    if not np.any(mask1) or not np.any(mask2):
        return np.nan

    # Surface points 추출 (경계 픽셀만)
    def get_surface(mask):
        eroded = binary_erosion(mask)
        surface = mask & ~eroded
        return surface

    surface1 = get_surface(mask1)
    surface2 = get_surface(mask2)

    if not np.any(surface1) or not np.any(surface2):
        return np.nan

    # Distance transform in mm (voxel spacing 반영)
    dt1 = distance_transform_edt(~surface1, sampling=spacing)
    dt2 = distance_transform_edt(~surface2, sampling=spacing)

    # 각 surface point에서 가장 가까운 거리
    distances1 = dt1[surface2 > 0]
    distances2 = dt2[surface1 > 0]

    all_distances = np.concatenate([distances1, distances2])

    # 95th percentile
    hd95 = np.percentile(all_distances, 95)

    return hd95

# path
gt_dir = Path(r" ")
pred_dir = Path(r"")

results = []

# GroundTruth 파일들 순회 (.nrrd 파일)
gt_files = sorted(gt_dir.glob("*.nrrd"))

for gt_file in gt_files:
    gt_name = gt_file.name


    base_name = gt_name.replace('.nrrd', '')
    if base_name.startswith('l'):
        base_name = base_name[1:]  # 'l' 제거

    pred_name = base_name + '.nii.gz'
    pred_file = pred_dir / pred_name


    if not pred_file.exists():
        print(f"⚠ {pred_name} 파일을 찾을 수 없습니다.")
        results.append({
            'GroundTruth_File': gt_name,
            'Prediction_File': pred_name,
            'HD95': np.nan,
            'Spacing_mm': None,
            'Status': 'Prediction file not found'
        })
        continue

    try:

        gt_data, gt_header = nrrd.read(str(gt_file))

        pred_img = nib.load(pred_file)
        pred_data = pred_img.get_fdata()

        gt_mask = gt_data > 0
        pred_mask = pred_data > 0

        if gt_mask.shape != pred_mask.shape:
            raise ValueError(f'Shape mismatch: {gt_mask.shape} vs {pred_mask.shape}')

        # Case-specific voxel spacing from the reference mask metadata
        spacing = get_spacing_from_nrrd_header(gt_header, gt_mask.ndim)

        hd95_value = compute_hd95(gt_mask, pred_mask, spacing)

        results.append({
            'GroundTruth_File': gt_name,
            'Prediction_File': pred_name,
            'HD95': hd95_value,
            'Spacing_mm': ' x '.join(f'{s:.4f}' for s in spacing),
            'Status': 'Success'
        })

        print(f"✓ {gt_name} <-> {pred_name}: HD95 = {hd95_value:.4f} mm")

    except Exception as e:
        print(f"✗ {gt_name} 처리 중 오류: {str(e)}")
        results.append({
            'GroundTruth_File': gt_name,
            'Prediction_File': pred_name,
            'HD95': np.nan,
            'Spacing_mm': None,
            'Status': f'Error: {str(e)}'
        })

df = pd.DataFrame(results)

output_file = 'test2_sam_HD95_Results2.xlsx'
df.to_excel(output_file, index=False)

print(f"\n{'='*60}")
print(f"총 {len(results)}개 파일 처리 완료")
print(f"성공: {(df['Status'] == 'Success').sum()}개")
print(f"실패: {(df['Status'] != 'Success').sum()}개")

valid_hd95 = df[df['Status'] == 'Success']['HD95']
if len(valid_hd95) > 0:
    print(f"\nHD95 통계 (mm):")
    print(f"  평균: {valid_hd95.mean():.4f}")
    print(f"  중앙값: {valid_hd95.median():.4f}")
    print(f"  최소: {valid_hd95.min():.4f}")
    print(f"  최대: {valid_hd95.max():.4f}")
    print(f"  표준편차: {valid_hd95.std():.4f}")

print(f"\n결과 파일 저장: {output_file}")
