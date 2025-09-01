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
from torch.utils.data import Subset
import numpy as np
import os
import json
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
import torch.nn as nn
import torchvision.models.video as models_video  # 如果你用的是 r3d_18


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
        radiomics_feats:[B, 3051]        (flattened 27 patches × 113-dim)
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



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 构建模型结构
cnn_model = GlobalMaskedFeatureSelector(in_channels=1, out_features=3051)
lr_model = InteractionLogisticRegression(input_size=3051)
fusion_model = CNNWithGlobalMasking(cnn_model, lr_model).to(device)

# 加载训练好的模型参数
fusion_model.load_state_dict(torch.load("best_model_27patch.pth", map_location=device))
fusion_model.eval()

# 分成 5 份
num_folds = 5
test_size = len(test_set)
indices = np.arange(test_size)
fold_size = test_size // num_folds

criterion = torch.nn.BCEWithLogitsLoss()

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score, confusion_matrix

# 存储每一折的结果
fold_metrics = {
    'loss': [], 'acc': [], 'f1': [], 'auc': [],
    'sensitivity': [], 'specificity': [],
    'precision_0': [], 'precision_1': []
}

for i in range(num_folds):
    start = i * fold_size
    end = (i + 1) * fold_size if i < num_folds - 1 else test_size
    fold_indices = indices[start:end]
    fold_subset = Subset(test_set, fold_indices)
    fold_loader = DataLoader(fold_subset, batch_size=4, shuffle=False, num_workers=0)

    preds, labels = [], []
    total_loss = 0

    with torch.no_grad():
        for images_3d, radiomics_feats, batch_labels in fold_loader:
            images_3d = images_3d.to(device)
            radiomics_feats = radiomics_feats.to(device)
            batch_labels = batch_labels.to(device).float()

            logits = fusion_model(images_3d, radiomics_feats)
            loss = criterion(logits.squeeze(1), batch_labels)

            total_loss += loss.item() * batch_labels.size(0)
            preds.extend((logits.sigmoid() > 0.5).long().squeeze(1).cpu().numpy())
            labels.extend(batch_labels.cpu().numpy())

    # Binary labels
    labels_bin = label_binarize(labels, classes=[0, 1])
    preds_bin = label_binarize(preds, classes=[0, 1])

    # 混淆矩阵
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # 计算指标
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro', zero_division=0)
    auc = roc_auc_score(labels_bin, preds_bin, average='macro')
    sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) != 0 else 0.0
    precision_per_class = precision_score(labels, preds, average=None, zero_division=0)
    precision_0, precision_1 = precision_per_class[0], precision_per_class[1]

    # 保存
    fold_metrics['loss'].append(total_loss / len(fold_subset))
    fold_metrics['acc'].append(acc)
    fold_metrics['f1'].append(f1)
    fold_metrics['auc'].append(auc)
    fold_metrics['sensitivity'].append(sensitivity)
    fold_metrics['specificity'].append(specificity)
    fold_metrics['precision_0'].append(precision_0)
    fold_metrics['precision_1'].append(precision_1)

    print(f"[Fold {i+1}] Acc: {acc:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}, Sens: {sensitivity:.4f}, Spec: {specificity:.4f}, P0: {precision_0:.4f}, P1: {precision_1:.4f}")


# 输出平均结果
print("\n=== Final Test Metrics (5-fold average) ===")
for metric in fold_metrics:
    avg = np.mean(fold_metrics[metric])
    print(f"{metric.upper()}: {avg:.4f}")
