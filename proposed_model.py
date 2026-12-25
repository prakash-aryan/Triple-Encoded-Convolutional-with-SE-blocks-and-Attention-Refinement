import os
os.environ['JAVA_HOME'] = '/usr/lib/jvm/java-17-openjdk-amd64'
os.environ['PYSPARK_PYTHON'] = '/usr/bin/python3'

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc
)
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import time
from tqdm import tqdm
import warnings
from torch.cuda.amp import autocast, GradScaler
warnings.filterwarnings('ignore')
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

spark = SparkSession.builder \
    .appName("Network Traffic Analysis") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

class NetworkDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class MultiHeadAttentionWithSE(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttentionWithSE, self).__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.se = SEBlock(d_model)

        self.layer_norm = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        batch_size = x.size(0)

        residual = x

        Q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        context = torch.matmul(attention, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(context)

        output = output.transpose(1, 2)
        output = self.se(output)
        output = output.transpose(1, 2)

        output = self.layer_norm(output + residual)

        return output

class EnhancedTECSAR(nn.Module):
    def __init__(self, input_features):
        super(EnhancedTECSAR, self).__init__()

        self.input_projection = nn.Linear(input_features, 256)
        self.input_norm = nn.LayerNorm(256)

        self.conv_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                SEBlock(256),
                nn.Dropout(0.2)
            ) for _ in range(3)
        ])

        self.attention_blocks = nn.ModuleList([
            MultiHeadAttentionWithSE(256, 8) for _ in range(3)
        ])

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 3)
        )

        self.aux_classifier = nn.Linear(256, 3)

    def forward(self, x):
        x = self.input_projection(x)
        x = self.input_norm(x)
        x = x.unsqueeze(2)

        aux_outputs = []
        for conv, attn in zip(self.conv_blocks, self.attention_blocks):
            x = conv(x)

            x_attn = x.transpose(1, 2)
            x_attn = attn(x_attn)
            x = x + x_attn.transpose(1, 2)

            aux_outputs.append(self.aux_classifier(x.mean(2)))

        avg_pooled = self.global_avg_pool(x).squeeze(2)
        max_pooled = self.global_max_pool(x).squeeze(2)
        x = torch.cat([avg_pooled, max_pooled], dim=1)

        main_output = self.classifier(x)

        if self.training:
            return main_output, aux_outputs
        return main_output

def prepare_data():
    df_spark = spark.read.csv('combined_data.csv', header=True, inferSchema=True)

    df_spark = df_spark.withColumn(
        'MI_L5_L3_ratio',
        F.col('MI_dir_L5_weight') / F.col('MI_dir_L3_weight')
    )
    df_spark = df_spark.withColumn(
        'HH_L5_L3_ratio',
        F.col('HH_L5_weight') / F.col('HH_L3_weight')
    )

    feature_cols = [
        'MI_dir_L5_weight', 'HH_L5_weight', 'HpHp_L5_weight',
        'MI_L5_L3_ratio', 'HH_L5_L3_ratio', 'MI_dir_L5_variance',
        'HH_L5_std', 'HH_jit_L5_weight', 'HH_jit_L5_variance',
        'HH_L5_magnitude', 'HH_L5_radius', 'HH_L5_covariance',
        'HH_L5_pcc'
    ]

    X = df_spark.select(feature_cols).toPandas().values
    y = df_spark.select([
        F.when(F.col('source_device').like('%benign%'), 0)
         .when(F.col('source_device').like('%mirai%'), 1)
         .when(F.col('source_device').like('%gafgyt%'), 2)
         .otherwise(3)
    ]).toPandas().values.ravel()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    return X_train, X_val, X_test, y_train, y_val, y_test

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction='none')

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()


def train_model(model, train_loader, val_loader, device, num_epochs=50):
    criterion = FocalLoss()
    aux_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )

    scaler = GradScaler()

    best_val_acc = 0
    patience_counter = 0
    patience_limit = 10

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            with autocast():
                main_output, aux_outputs = model(inputs)
                main_loss = criterion(main_output, labels)

                aux_loss = sum(aux_criterion(aux_out, labels) for aux_out in aux_outputs)
                loss = main_loss + 0.3 * aux_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            _, predicted = main_output.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total

        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')

        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
            }, 'best_enhanced_tecsar_model.pth')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print("Early stopping triggered")
                break

    return train_losses, val_losses, train_accs, val_accs

def evaluate_model(model, test_loader, device):
    model.eval()
    predictions = []
    true_labels = []
    probabilities = []

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='Evaluating'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)

            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())
            true_labels.extend(labels.numpy())

    predictions = np.array(predictions)
    probabilities = np.array(probabilities)
    true_labels = np.array(true_labels)

    metrics = {
        'accuracy': accuracy_score(true_labels, predictions),
        'precision': precision_score(true_labels, predictions, average='weighted'),
        'recall': recall_score(true_labels, predictions, average='weighted'),
        'f1': f1_score(true_labels, predictions, average='weighted')
    }

    for i in range(3):
        fpr, tpr, _ = roc_curve((true_labels == i).astype(int), probabilities[:, i])
        metrics[f'roc_auc_class_{i}'] = auc(fpr, tpr)

    return metrics, predictions, true_labels, probabilities

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading and preparing data...")
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data()

    train_dataset = NetworkDataset(X_train, y_train)
    val_dataset = NetworkDataset(X_val, y_val)
    test_dataset = NetworkDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=256, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=256, pin_memory=True)

    model = EnhancedTECSAR(input_features=X_train.shape[1]).to(device)

    print("Starting training...")
    start_time = time.time()
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, device)
    training_time = time.time() - start_time

    checkpoint = torch.load('best_enhanced_tecsar_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics, predictions, true_labels, probabilities = evaluate_model(model, test_loader, device)

    metrics['training_time'] = training_time

    print("\nFinal Results:")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")

    print("\nClassification Report:")
    print(classification_report(true_labels, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(true_labels, predictions))

    results = pd.DataFrame([metrics])
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results.to_csv(f'enhanced_tecsar_results_{timestamp}.csv', index=False)

    spark.stop()

if __name__ == "__main__":
    main()
