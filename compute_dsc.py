
import numpy as np
import nibabel as nib
import nrrd
from pathlib import Path
import pandas as pd

def compute_dsc(mask1, mask2):
    """
    DSC = 2 * |A ∩ B| / (|A| + |B|)
    """
    # 마스크가 비어있는지 확인
    if not np.any(mask1) and not np.any(mask2):
        return 1.0  
    
    if not np.any(mask1) or not np.any(mask2):
        return 0.0  
    
    intersection = np.sum(mask1 & mask2)
    sum_masks = np.sum(mask1) + np.sum(mask2)
    
    # DSC 계산
    dsc = (2.0 * intersection) / sum_masks
    
    return dsc


gt_dir = Path(r" ")
pred_dir = Path(r" ")

results = []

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
            'DSC': np.nan,
            'Status': 'Prediction file not found'
        })
        continue
    
    try:

        gt_data, gt_header = nrrd.read(str(gt_file))
        
        pred_img = nib.load(pred_file)
        pred_data = pred_img.get_fdata()
        
        gt_mask = gt_data > 0
        pred_mask = pred_data > 0
        
        dsc_value = compute_dsc(gt_mask, pred_mask)
        
        results.append({
            'GroundTruth_File': gt_name,
            'Prediction_File': pred_name,
            'DSC': dsc_value,
            'Status': 'Success'
        })
        
        print(f"✓ {gt_name} <-> {pred_name}: DSC = {dsc_value:.4f}")
        
    except Exception as e:
        print(f"✗ {gt_name} 처리 중 오류: {str(e)}")
        results.append({
            'GroundTruth_File': gt_name,
            'Prediction_File': pred_name,
            'DSC': np.nan,
            'Status': f'Error: {str(e)}'
        })

df = pd.DataFrame(results)

output_file = 'Results.xlsx'
df.to_excel(output_file, index=False)

print(f"\n{'='*60}")
print(f"총 {len(results)}개 파일 처리 완료")
print(f"성공: {(df['Status'] == 'Success').sum()}개")
print(f"실패: {(df['Status'] != 'Success').sum()}개")

valid_dsc = df[df['Status'] == 'Success']['DSC']
if len(valid_dsc) > 0:
    print(f"\nDSC 통계:")
    print(f"  평균: {valid_dsc.mean():.4f}")
    print(f"  중앙값: {valid_dsc.median():.4f}")
    print(f"  최소: {valid_dsc.min():.4f}")
    print(f"  최대: {valid_dsc.max():.4f}")
    print(f"  표준편차: {valid_dsc.std():.4f}")

print(f"\n결과 파일 저장: {output_file}")