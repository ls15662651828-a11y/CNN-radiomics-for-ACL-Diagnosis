import pandas as pd

pd_data = pd.read_csv('/home/yaxi/kaggle_dataset/metadata_new.csv')
pd_data['examId'] = pd_data['examId'].astype(str)
pd_data

from pathlib import Path

nii_gz_list = list(Path('/home/yaxi/kaggle_dataset').glob('**/*.nii.gz'))
nii_gz_list = [str(i) for i in nii_gz_list]
name_list = [i.split('/')[-1].split('_')[1].split('-')[0] for i in nii_gz_list]
series_list = [i.split('/')[-1].split('-')[1].split('.nii')[0] for i in nii_gz_list]

pd_nii = pd.DataFrame({'examId':name_list, 'seriesNo':series_list,'path':nii_gz_list})
pd_data['seriesNo'] = pd_data['seriesNo'].astype(str)
pd_nii['seriesNo'] = pd_nii['seriesNo'].astype(str)

pd_data_final = pd_data.merge(pd_nii, on=['examId', 'seriesNo'], how='inner')
pd_data_final

import torch
import torch.nn as nn
import torchvision.models.video as models_video  # 如果你用的是 r3d_18
import json
import os


class GlobalMaskedFeatureSelector(nn.Module):
    def __init__(self, in_channels=1, out_features=3051, dropout_prob=0.4, save_path="feature_importance_27patch.json"):
        super(GlobalMaskedFeatureSelector, self).__init__()
        self.save_path = save_path
        
        resnet3d = models_video.r3d_18(weights=models_video.R3D_18_Weights.DEFAULT) 
        self.resnet = nn.Sequential(*list(resnet3d.children())[:-1]) 
        resnet3d.stem[0] = nn.Conv3d(in_channels, 64, kernel_size=(3, 7, 7),
                                     stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        self.resnet = nn.Sequential(*list(resnet3d.children())[:-1])  # 去除最后一层 FC
        
        dummy_input = torch.randn(1, in_channels, 36, 128, 128)  # 模拟插值后的图像尺寸
        with torch.no_grad():
            feature_dim = self.resnet(dummy_input).view(1, -1).size(1)

        self.fc = nn.Sequential(
            nn.Linear(feature_dim, out_features),
            nn.LayerNorm(out_features)
        )

        nn.init.constant_(self.fc[0].bias, -3.0)
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, x):
        x = self.resnet(x)
        x = torch.flatten(x, start_dim=1)
        x = self.dropout(x)
        x = self.fc(x)
        return torch.sigmoid(x)
    
    def save_patient_feature_importances(self, feature_dict=None, save_path=None):
        """
        Save feature importance dict to JSON. If no dict is provided, will use self.feature_importance_dict
        """
        final_path = save_path or self.save_path
        feature_dict = feature_dict or getattr(self, 'feature_importance_dict', None)
    
        if feature_dict is None:
            print("[WARNING] No feature importance dict found. Nothing to save.")
            return
    
        dir_path = os.path.dirname(final_path)
        if dir_path:  # 目录非空才创建
           os.makedirs(dir_path, exist_ok=True)

        with open(final_path, 'w') as f:
            json.dump(feature_dict, f, indent=4)
        print(f"[INFO] Saved feature importance to: {final_path}")


    def load_feature_importance(self):

        if not os.path.exists(self.save_path):
            print(f"[WARNING] No saved feature importance found at {self.save_path}")
            return None

        with open(self.save_path, 'r') as f:
            data = json.load(f)
        print(f"[INFO] Loaded feature importances from {self.save_path}")
        return data
    
import torch
import torch.nn as nn

class InteractionLogisticRegression(nn.Module):
    def __init__(self, input_size=3051):
        super(InteractionLogisticRegression, self).__init__()
        self.linear = nn.Linear(input_size, 1)
        
        self.interaction_layer = nn.Sequential(
            nn.Linear(input_size, input_size),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.final_layer = nn.Linear(1 + input_size, 1)

    def forward(self, x):
        # Linear logits
        linear_logits = self.linear(x)  # (B, num_classes)

        # Interaction features
        interaction_feats = self.interaction_layer(x)  # (B, input_size)

        # Concatenate
        combined = torch.cat([linear_logits, interaction_feats], dim=1)  # (B, input_size + num_classes)

        logits = self.final_layer(combined)  # (B, num_classes)
        return logits
    
import torch
import torch.nn as nn

class CNNWithGlobalMasking(nn.Module):
    def __init__(self, cnn_model, lr_model, dropout_prob=0.4):
        """
        cnn_model: CNN that outputs a feature weight mask [B, 3051]
        lr_model:  Logistic regression model (e.g., InteractionLogisticRegression)
        """
        super(CNNWithGlobalMasking, self).__init__()
        self.cnn_model = cnn_model
        self.lr_model = lr_model
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, images_3d, radiomics_feats):
        """
        images_3d:      [B, 1, D, H, W] (e.g., MRI volumes)
        radiomics_feats:[B, 5301]        (flattened 27 patches × 113-dim)
        Returns:        [B, 2] logits for binary classification
        """
        # 1. 获取 CNN 输出的特征重要性权重（掩码）
        feature_importance = self.cnn_model(images_3d)  # [B, 3051]

        # 2. dropout 防止 radiomics 过拟合
        radiomics_feats = self.dropout(radiomics_feats)  # [B, 3051]

        # 3. Element-wise 融合特征
        if feature_importance.shape != radiomics_feats.shape:
            raise ValueError(f"[ERROR] Shape mismatch: CNN mask {feature_importance.shape}, radiomics {radiomics_feats.shape}")

        masked_feats = radiomics_feats * feature_importance  # [B, 3051]

        # 4. 分类器处理融合特征
        logits = self.lr_model(masked_feats)  # [B, 2]
        return logits
    

import torch
import numpy as np
import math
import logging
import warnings

import SimpleITK as sitk




from torchradiomics import (
    TorchRadiomicsGLCM,
    TorchRadiomicsGLDM,
    TorchRadiomicsGLRLM,
    TorchRadiomicsGLSZM,
    TorchRadiomicsNGTDM,
    TorchRadiomicsFirstOrder,
    inject_torch_radiomics
)
logging.getLogger("torchradiomics").setLevel(logging.ERROR)


def first_order_and_shape_features(x, voxelArrayShift=0, pixelSpacing=[1.0, 1.0, 1.0], binWidth=None):
    # Apply voxel array shift to avoid negative values
    x = x + voxelArrayShift
    Np = x.numel()
    X = x.view(-1)

    device = X.device

    # histogram
    if binWidth:
        min_val, max_val = X.min(), X.max()
        bins = int(((max_val - min_val) / binWidth).item()) + 1
        hist = torch.histc(X, bins=bins, min=min_val.item(), max=max_val.item())
    else:
        Ng = 256
        min_val, max_val = X.min(), X.max()
        hist = torch.histc(X, bins=Ng, min=min_val.item(), max=max_val.item())

    p_i = hist / Np
    p_i = p_i[p_i > 0]

    # voxel volume
    voxel_volume = torch.tensor(pixelSpacing, device=device).prod()

    # first-order features
    energy  = torch.sum(X ** 2)
    total_energy = voxel_volume * energy
    eps     = torch.tensor(2.2e-16, device=device)
    entropy = -torch.sum(p_i * torch.log2(p_i + eps))
    minimum = X.min()
    perc10  = torch.quantile(X, 0.1)
    perc90  = torch.quantile(X, 0.9)
    maximum = X.max()
    mean    = X.mean()
    median  = X.median()
    iqr     = torch.quantile(X, 0.75) - torch.quantile(X, 0.25)
    range_  = maximum - minimum
    mad     = torch.mean(torch.abs(X - mean))

    # robust MAD
    X_10_90 = X[(X >= perc10) & (X <= perc90)]
    mean_10_90 = torch.mean(X_10_90)
    rmad    = torch.mean(torch.abs(X_10_90 - mean_10_90))

    rms     = torch.sqrt(torch.mean(X ** 2))
    std     = X.std()
    if std.item() != 0:
        skew   = torch.mean(((X - mean) / std) ** 3)
        kurt   = torch.mean(((X - mean) / std) ** 4)
    else:
        skew, kurt = torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
    var     = X.var()
    uniform = torch.sum(p_i ** 2)

    # shape
    volume, surface_area = _calculate_geometric_features(x, pixelSpacing)
    eigvals, diameters, max2d = _calculate_eigenvalues_and_diameters(x, pixelSpacing)

    # assemble
    features = {
        "Energy": energy,
        "TotalEnergy": total_energy,
        "Entropy": entropy,
        "Minimum": minimum,
        "10Percentile": perc10,
        "90Percentile": perc90,
        "Maximum": maximum,
        "Mean": mean,
        "Median": median,
        "InterquartileRange": iqr,
        "Range": range_,
        "MeanAbsoluteDeviation": mad,
        "RobustMeanAbsoluteDeviation": rmad,
        "RootMeanSquared": rms,
        "StandardDeviation": std,
        "Skewness": skew,
        "Kurtosis": kurt,
        "Variance": var,
        "Uniformity": uniform,
        "MeshVolume": volume,
        "VoxelVolume": volume * torch.tensor(pixelSpacing, device=device).prod(),
        "SurfaceArea": surface_area,
        "SurfaceVolumeRatio": surface_area / volume if volume > 0 else 0,
        "Sphericity": _calculate_sphericity(volume, surface_area),
        "Compactness1": _calculate_compactness1(volume, surface_area),
        "Compactness2": _calculate_compactness2(volume, surface_area),
        "Flatness": _calculate_flatness(eigvals),
        "Elongation": _calculate_elongation(eigvals),
        "LeastAxisLength": diameters[0],
        "MinorAxisLength": diameters[1],
        "MajorAxisLength": diameters[2],
        "Maximum2DDiameterColumn": max2d[0],
        "Maximum2DDiameterRow":    max2d[1],
        "Maximum2DDiameterSlice":  max2d[2],
        "Maximum3DDiameter":       diameters[2],
    }

    # validate
    valids = 0
    invalids = []
    for k,v in features.items():
        if isinstance(v, torch.Tensor):
            if torch.isnan(v).any() or torch.isinf(v).any():
                invalids.append(k)
            else:
                valids += 1
        else:
            if math.isnan(v) or math.isinf(v):
                invalids.append(k)
            else:
                valids += 1

    #print(f"[INFO] First-order & shape valid: {valids}, invalid: {invalids}")
    return features, list(features.keys())


def _calculate_geometric_features(image, voxel_spacing):
    if image.dim() == 3:
        image = image.unsqueeze(0).unsqueeze(0)
    voxel_vol = torch.tensor(voxel_spacing).prod()
    vol = (image > 0).sum().float() * voxel_vol

    boundary = torch.logical_xor(
        image > 0,
        torch.nn.functional.max_pool3d(image.float(), 3, stride=1, padding=1) > 0
    )
    vsurf = 2 * (
        voxel_spacing[1]*voxel_spacing[2] +
        voxel_spacing[0]*voxel_spacing[2] +
        voxel_spacing[0]*voxel_spacing[1]
    )
    surf = boundary.sum().float() * vsurf
    return vol, surf


def _calculate_eigenvalues_and_diameters(image, voxel_spacing):
    coords = torch.nonzero(image > 0).float()
    if coords.numel() == 0:
        zero = torch.zeros(3, device=image.device)
        return zero, zero, zero

    coords = coords[:, :3] * torch.tensor(voxel_spacing, device=image.device)
    centered = coords - coords.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / (coords.size(0) - 1)
    eigvals = torch.linalg.eigvalsh(cov)
    eigvals, _ = torch.sort(eigvals)
    diameters = 4 * torch.sqrt(eigvals)

    # 2D diameters
    col = coords[:,1].max() - coords[:,1].min()
    row = coords[:,2].max() - coords[:,2].min()
    slc = coords[:,0].max() - coords[:,0].min()
    return eigvals, diameters, torch.tensor([col,row,slc], device=image.device)


def _calculate_sphericity(vol, surf):
    return (36*torch.pi*vol**2)**(1/3) / surf if surf>0 else 0.0


def _calculate_compactness1(vol, surf):
    return vol / torch.sqrt(torch.pi * surf**3) if surf>0 else 0.0


def _calculate_compactness2(vol, surf):
    return (36*torch.pi*vol**2) / (surf**3) if surf>0 else 0.0


def _calculate_flatness(eigvals):
    return float(torch.sqrt(eigvals[0] / (eigvals[-1] + 1e-9))) if eigvals[-1]>0 else 0.0


def _calculate_elongation(eigvals):
    return float(torch.sqrt(eigvals[1] / (eigvals[-1] + 1e-9))) if eigvals[-1]>0 else 0.0


def extract_all_radiomics(x, voxelArrayShift=0, pixelSpacing=[1.0,1.0,1.0], binWidth=None):
    # 1) first-order + shape
    fo_dict, fo_names = first_order_and_shape_features(x, voxelArrayShift, pixelSpacing, binWidth)

    # 2) PyTorch → NumPy → SITK image + mask
    img_np  = x.to(dtype=torch.float64, device=x.device).cpu().numpy()
    mask_np = (x > 0).to(dtype=torch.uint8, device=x.device).cpu().numpy()
    sitk_img  = sitk.GetImageFromArray(img_np)
    sitk_mask = sitk.GetImageFromArray(mask_np)
    # SITK spacing expects (x,y,z)
    sitk_img.SetSpacing((pixelSpacing[2], pixelSpacing[1], pixelSpacing[0]))
    sitk_mask.SetSpacing((pixelSpacing[2],pixelSpacing[1],pixelSpacing[0]))

    # 3) Inject defaults & build extractors
    inject_torch_radiomics()
    base_kwargs = dict(
        voxelBased=False,
        padDistance=1,
        kernelRadius=1,
        maskedKernel=False,
        voxelBatch=512,
        dtype=torch.float64,
        device= x.device
    )
    extractors = [
        TorchRadiomicsGLCM( sitk_img, sitk_mask, **base_kwargs),
        TorchRadiomicsGLDM( sitk_img, sitk_mask, **base_kwargs),
        TorchRadiomicsGLRLM(sitk_img, sitk_mask, **base_kwargs),
        TorchRadiomicsGLSZM(sitk_img, sitk_mask, **base_kwargs),
        TorchRadiomicsNGTDM(sitk_img,sitk_mask, **base_kwargs),
    ]

    # 4) execute & collect
    matrix_dict  = {}
    matrix_names = []
    for ext in extractors:
        feats = ext.execute()
        for k, v in feats.items():
            # skip any feature maps (SimpleITK Image) and non-numerical entries
            if isinstance(v, sitk.Image):
                continue
            # convert scalar to tensor
            matrix_dict[k] = torch.as_tensor(v, device=x.device) \
                             if not isinstance(v, torch.Tensor) else v
            matrix_names.append(k)

    # merge
    all_dict  = {**fo_dict, **matrix_dict}
    all_names = fo_names + matrix_names
    return all_dict, all_names


if __name__ == "__main__":
    # minimal smoke test
    # test_img = torch.rand(18,76,128) * 100
    test_img = torch.rand(9, 38, 64) * 100
    # test_img[test_img<20] = 0
    print(test_img.shape)
    print(torch.max(test_img), torch.min(test_img))

    feats, names = extract_all_radiomics(
        test_img,
        voxelArrayShift=0,
        pixelSpacing=[1.0,1.0,1.0],
        binWidth=5.0
    )
    print(len(feats), len(names))

    print(f"Extracted {len(names)} features:")
    for nm in names[:110]:
        val = feats[nm]
        if isinstance(val, torch.Tensor): val = val.item()
        print(f"  {nm:25s} = {val:.4f}")

    # check validity
    bad = [n for n,v in feats.items()
           if (isinstance(v,torch.Tensor) and (torch.isnan(v)|torch.isinf(v)).any())]
    print("[OK]" if not bad else f"[ERROR] Invalid: {bad}")

import torch

def split_tensor_27_cubes(tensor):
    """
    使用torch.split的方法
    """
    d, h, w = tensor.shape

    # 在每个维度上分割为2部分
    d, h, w = tensor.shape
    d_splits = torch.tensor_split(tensor, [d//3, 2*d//3], dim=0)
    cubes = []
    for d_part in d_splits:
        h_splits = torch.tensor_split(d_part, [h//3, 2*h//3], dim=1)
        for h_part in h_splits:
            w_splits = torch.tensor_split(h_part, [w//3, 2*w//3], dim=2)
            cubes.extend(w_splits)
    return cubes  # length = 27

import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib

feats_list = []
all_label_array = pd_data_final['aclDiagnosis'].values

position_list = []
for dz in [1/6, 3/6, 5/6]:
    for dy in [1/6, 3/6, 5/6]:
        for dx in [1/6, 3/6, 5/6]:
            position_list.append([dz, dy, dx])
position_array = np.array(position_list)  # shape: (27, 3)


# 目标插值大小
target_size = (36, 128, 128)

import os

radiomics_feature_file = "radiomics_features_27x113.npy"
radiomics_label_file = "radiomics_labels.npy"

if os.path.exists(radiomics_feature_file) and os.path.exists(radiomics_label_file):
    print("[INFO] Radiomics features already exist. Skipping extraction.")
    all_fea_array = np.load(radiomics_feature_file)
    all_label_array = np.load(radiomics_label_file)
else:
    print("[INFO] Extracting radiomics features...")
    feats_list = []
    all_label_array = pd_data_final['aclDiagnosis'].values

    for one_path in pd_data_final['path'][:]:
        # 加载原图像数据
        img = nib.load(one_path)
        one_data = img.get_fdata()  # shape: (D, H, W)

        # 转为 tensor 并插值
        image_tensor = torch.tensor(one_data).unsqueeze(0).unsqueeze(0).float()  # (1, 1, D, H, W)

        # 插值为 (1, 1, 36, 128, 128)
        image_tensor = F.interpolate(
            image_tensor,
            size=target_size,  # (D, H, W)
            mode='trilinear',
            align_corners=False
        ).squeeze(0)  # 变为 (1, D, H, W)

        # 现在 image_tensor.shape: (1, 36, 128, 128)
        image_tensor = image_tensor.squeeze(0)  # (36, 128, 128)

        # 裁剪中间区域
        D, H, W = image_tensor.shape
        # print(D,H,W)

        d = int(D * 0.5) 
        h = int(H * 0.3)
        w = int(W * 0.5)
        # print(d,h,w)

        x = (D - d) // 2
        y = (H - h) // 2
        z = (W - w) // 2
        # print(x,y,z)

        cropped = image_tensor[x:x+d, y:y+h, z:z+w]  # shape: (d, h, w)

        # 分 8 个小块
        cro_tensor = cropped.contiguous()
        tensor_list = split_tensor_27_cubes(cro_tensor)

        one_sample_list = []
        for i, one_tensor in enumerate(tensor_list):
            feats, names = extract_all_radiomics(
                one_tensor,
                voxelArrayShift=0,
                pixelSpacing=[1.0, 1.0, 1.0],
                binWidth=5.0
            )
            one_fea = [feats[nm] for nm in names[:110]]
            one_fea += list(position_array[i])  # 添加位置编码
            one_sample_list.append(np.array(one_fea))  # 每 patch: (113,)

        one_sample_array = np.array(one_sample_list)  # shape: (27, 113)
        feats_list.append(one_sample_array)

    # 最终输出
    all_fea_array = np.array(feats_list)  # shape: (N, 27, 113)
    print(all_fea_array.shape, all_label_array.shape)
    np.save("radiomics_features_27x113.npy", all_fea_array)
    np.save("radiomics_labels.npy", all_label_array)

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm

# 设置目标尺寸
target_size = (36, 128, 128)

# 读取路径
csv_path = '/home/yaxi/kaggle_dataset/metadata_new.csv'
pd_data = pd.read_csv(csv_path)
pd_data['examId'] = pd_data['examId'].astype(str)

from pathlib import Path

nii_gz_list = list(Path('/home/yaxi/kaggle_dataset').glob('**/*.nii.gz'))
nii_gz_list = [str(i) for i in nii_gz_list]
name_list = [i.split('/')[-1].split('_')[1].split('-')[0] for i in nii_gz_list]
series_list = [i.split('/')[-1].split('-')[1].split('.nii')[0] for i in nii_gz_list]

pd_nii = pd.DataFrame({'examId': name_list, 'seriesNo': series_list, 'path': nii_gz_list})
pd_data['seriesNo'] = pd_data['seriesNo'].astype(str)
pd_nii['seriesNo'] = pd_nii['seriesNo'].astype(str)

pd_data_final = pd_data.merge(pd_nii, on=['examId', 'seriesNo'], how='inner')

# 插值 & 缓存
interpolated_images = []

for one_path in tqdm(pd_data_final['path'], desc="Processing MRI"):
    img = nib.load(one_path)
    data = img.get_fdata()  # shape: (D, H, W)

    tensor = torch.tensor(data).unsqueeze(0).unsqueeze(0).float()  # (1,1,D,H,W)
    tensor = F.interpolate(tensor, size=target_size, mode='trilinear', align_corners=False)

    interpolated_images.append(tensor.squeeze(0).numpy())  # shape: (1,D,H,W)

interpolated_array = np.array(interpolated_images)  # shape: (N, 1, D, H, W)

np.save("interpolated_mri_images.npy", interpolated_array)
print(f"[INFO] Saved interpolated MRI array: shape = {interpolated_array.shape}")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import nibabel as nib
import torch.nn.functional as F
from tqdm import tqdm
import pandas as pd

class ACLFusionCachedDataset(Dataset):
    def __init__(self, feature_file, label_file, image_file):
        self.radiomics = np.load(feature_file)  # (N, 27, 113)
        self.labels = np.load(label_file)       # (N,)
        self.images = np.load(image_file, mmap_mode='r')  # memory efficient!
        assert len(self.radiomics) == len(self.labels) == len(self.images)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = torch.tensor(self.images[idx]).float()      # (1, D, H, W)
        rad_fea = torch.tensor(self.radiomics[idx].reshape(-1)).float()  # (3051,)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)  # 输出 float


        return image, rad_fea, label
    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cnn_model = GlobalMaskedFeatureSelector(in_channels=1, out_features=3051)
lr_model = InteractionLogisticRegression(input_size=3051)
fusion_model = CNNWithGlobalMasking(cnn_model, lr_model).to(device)

# 假设顺序一致，提取路径列表
path_list = pd_data_final['path'].tolist()

dataset = ACLFusionCachedDataset(
    feature_file="radiomics_features_27x113.npy",
    label_file="radiomics_labels.npy",
    image_file="interpolated_mri_images.npy"
)


# 划分 train / val / test
val_ratio = 0.2
test_ratio = 0.1
total_len = len(dataset)
val_len = int(total_len * val_ratio)
test_len = int(total_len * test_ratio)
train_len = total_len - val_len - test_len

train_set, val_set, test_set = random_split(dataset, [train_len, val_len, test_len],
                                            generator=torch.Generator().manual_seed(42))

batch_size = 4
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

class EarlyStopping:
    def __init__(self, patience=120, delta=0.0):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.is_best = False

    def __call__(self, val_f1):
        score = val_f1
        if self.best_score is None:
            self.best_score = score
            self.is_best = True
        elif score > self.best_score + self.delta:
             self.best_score = score
             self.counter = 0
             self.is_best = True
        else:
            self.counter += 1
            self.is_best = False
            if self.counter >= self.patience:
                self.early_stop = True

from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, confusion_matrix, precision_score
from sklearn.preprocessing import label_binarize

from collections import Counter

# 提取 train_set 标签
train_labels = [int(train_set[i][2]) for i in range(len(train_set))]
label_counts = Counter(train_labels)
num_0 = label_counts[0]
num_1 = label_counts[1]

print(f"[INFO] Train set label counts: 0 → {num_0}, 1 → {num_1}")

# 计算 BCE 的正类权重
pos_weight = torch.tensor([num_0 / num_1], dtype=torch.float32).to(device)

# 定义损失函数
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(fusion_model.parameters(), lr=5e-4, weight_decay=1e-5)
num_epochs = 1000
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, steps_per_epoch=len(train_loader), epochs=num_epochs)

early_stopper = EarlyStopping(patience=120, delta=0.001)


for epoch in range(num_epochs):
    fusion_model.train()
    train_preds, train_labels = [], []
    total_train_loss = 0

    for images_3d, radiomics_feats, labels in train_loader:
        images_3d = images_3d.to(device)
        radiomics_feats = radiomics_feats.to(device)
        labels = labels.to(device).unsqueeze(1)

        logits = fusion_model(images_3d, radiomics_feats)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_train_loss += loss.item() * labels.size(0)
        # 训练集
        probs = torch.sigmoid(logits).squeeze()  # shape: [B]
        preds = (probs > 0.5).long()              # shape: [B]
        train_preds.extend(preds.cpu().numpy())
        train_labels.extend(labels.cpu().numpy())  # label 是 float32 没问题


    train_loss = total_train_loss / len(train_loader.dataset)
    train_acc = accuracy_score(train_labels, train_preds)
    train_precision = precision_score(train_labels, train_preds, average='macro', zero_division=0)
    train_precision_0 = precision_score(train_labels, train_preds, pos_label=0, average='binary', zero_division=0)
    train_precision_1 = precision_score(train_labels, train_preds, pos_label=1, average='binary', zero_division=0)
    train_recall = recall_score(train_labels, train_preds, average='macro', zero_division=0)
    cm_train = confusion_matrix(train_labels, train_preds, labels=[0, 1])
    tn, fp, fn, tp = cm_train.ravel()
    train_specificity = tn / (tn + fp + 1e-8)
    train_f1 = f1_score(train_labels, train_preds, average='macro', zero_division=0)
    train_auc = roc_auc_score(
        label_binarize(train_labels, classes=[0, 1]),
        label_binarize(train_preds, classes=[0, 1]),
        average='macro'
    )

    # 验证集评估
    fusion_model.eval()
    val_preds, val_labels = [], []
    total_val_loss = 0

    with torch.no_grad():
        for images_3d, radiomics_feats, labels in val_loader:
            images_3d = images_3d.to(device)
            radiomics_feats = radiomics_feats.to(device)
            labels = labels.to(device).unsqueeze(1)

            logits = fusion_model(images_3d, radiomics_feats)
            loss = criterion(logits, labels)

            total_val_loss += loss.item() * labels.size(0)
            probs = torch.sigmoid(logits).squeeze()
            preds = (probs > 0.5).long()
            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

        # === 可选：每 N 个 epoch 打印一次 Top-K 特征重要性 ===
    if (epoch + 1) % 10 == 0:
        with torch.no_grad():
            all_feature_importance = {}  # 用于收集整个验证集掩码

            for batch_idx, (images_3d, radiomics_feats, labels) in enumerate(val_loader):
                images_3d = images_3d.to(device)

                # 获取特征掩码 [B, 3051]
                feature_importance = fusion_model.cnn_model(images_3d)

                for i in range(feature_importance.size(0)):
                    sample_idx = batch_idx * batch_size + i
                    vector = feature_importance[i].detach().cpu().numpy()
                    all_feature_importance[f"val_sample_{sample_idx}"] = vector.tolist()
 
                    subpatch_scores = vector.reshape(27, 113).mean(axis=1)
                    all_feature_importance[f"val_sample_{sample_idx}_subpatch_avg"] = subpatch_scores.tolist()                  
                    
                    # 只打印前两个样本
                    # if i < 2:
                    #     sorted_idx = np.argsort(vector)[::-1]  # 降序排列
                    #     print(f"\n[INFO] Epoch {epoch+1}, Sample {sample_idx}: Top 10 Important Features:")
                    #     for rank, idx_ in enumerate(sorted_idx[:10]):
                    #         print(f"   Rank {rank+1}: Feature {idx_} → Importance = {vector[idx_]:.6f}")
                    
                    #     print(f"[INFO] Epoch {epoch+1}, Sample {sample_idx}: Least 10 Important Features:")
                    #     for rank, idx_ in enumerate(sorted_idx[-10:]):
                    #         print(f"   Rank {3051-10+rank+1}: Feature {idx_} → Importance = {vector[idx_]:.6f}")
        
            # 存储到模型类中备用
            fusion_model.cnn_model.feature_importance_dict = all_feature_importance



    val_loss = total_val_loss / len(val_loader.dataset)
    val_acc = accuracy_score(val_labels, val_preds)
    val_precision = precision_score(val_labels, val_preds, average='macro', zero_division=0)
    val_precision_0 = precision_score(val_labels, val_preds, pos_label=0, average='binary', zero_division=0)
    val_precision_1 = precision_score(val_labels, val_preds, pos_label=1, average='binary', zero_division=0)
    val_recall = recall_score(val_labels, val_preds, average='macro', zero_division=0)
    cm_val = confusion_matrix(val_labels, val_preds, labels=[0, 1])
    tn, fp, fn, tp = cm_val.ravel()
    val_specificity = tn / (tn + fp + 1e-8)
    val_f1 = f1_score(val_labels, val_preds, average='macro', zero_division=0)
    val_auc = roc_auc_score(
        label_binarize(val_labels, classes=[0, 1]),
        label_binarize(val_preds, classes=[0, 1]),
        average='macro'
    )

    print(f"Epoch {epoch+1:02d}:")
    print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, Precision: {train_precision:.4f} (0: {train_precision_0:.4f}, 1: {train_precision_1:.4f}), Recall: {train_recall:.4f}, F1: {train_f1:.4f}, Specificity: {train_specificity:.4f}, AUC: {train_auc:.4f}")
    print(f"  Val   - Loss: {val_loss:.4f},   Acc: {val_acc:.4f},   Precision: {val_precision:.4f} (0: {val_precision_0:.4f}, 1: {val_precision_1:.4f}), Recall: {val_recall:.4f}, F1: {val_f1:.4f}, Specificity: {val_specificity:.4f}, AUC: {val_auc:.4f}")

    # Early stopping 
    early_stopper(val_f1)
    print(f"[DEBUG] val_f1 = {val_f1:.4f}, is_best = {early_stopper.is_best}, best_score = {early_stopper.best_score:.4f}")
    if early_stopper.is_best:
        torch.save(fusion_model.state_dict(), 'best_model_27patch.pth')
        print(f"[INFO] Best model_2nd saved at epoch {epoch+1}")

    if early_stopper.early_stop:
        print(f"[INFO] Early stopping triggered at epoch {epoch+1}")
        break


# === 最后 epoch 强制再收集一次 feature importance 并保存 ===
with torch.no_grad():
    all_feature_importance = {}
    for batch_idx, (images_3d, _, _) in enumerate(val_loader):
        images_3d = images_3d.to(device)
        feature_importance = fusion_model.cnn_model(images_3d)
        for i in range(feature_importance.size(0)):
            sample_idx = batch_idx * batch_size + i
            vector = feature_importance[i].detach().cpu().numpy()
            all_feature_importance[f"val_sample_{sample_idx}"] = vector.tolist()

    fusion_model.cnn_model.feature_importance_dict = all_feature_importance
    fusion_model.cnn_model.save_patient_feature_importances()
