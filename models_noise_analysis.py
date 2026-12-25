import os
os.environ['JAVA_HOME'] = '/usr/lib/jvm/java-17-openjdk-amd64'
os.environ['PYSPARK_PYTHON'] = '/usr/bin/python3'

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
import warnings
warnings.filterwarnings('ignore')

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

        for conv, attn in zip(self.conv_blocks, self.attention_blocks):
            x = conv(x)
            x_attn = x.transpose(1, 2)
            x_attn = attn(x_attn)
            x = x + x_attn.transpose(1, 2)

        avg_pooled = self.global_avg_pool(x).squeeze(2)
        max_pooled = self.global_max_pool(x).squeeze(2)
        x = torch.cat([avg_pooled, max_pooled], dim=1)

        return self.classifier(x)

def load_data():
    print("Loading data...")
    spark = SparkSession.builder \
        .appName("TECSAR Analysis") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    df = spark.read.csv('combined_data.csv', header=True, inferSchema=True)

    feature_cols = [
        'MI_dir_L5_weight', 'HH_L5_weight', 'HpHp_L5_weight',
        'MI_L5_L3_ratio', 'HH_L5_L3_ratio', 'MI_dir_L5_variance',
        'HH_L5_std', 'HH_jit_L5_weight', 'HH_jit_L5_variance',
        'HH_L5_magnitude', 'HH_L5_radius', 'HH_L5_covariance',
        'HH_L5_pcc'
    ]

    df = df.withColumn(
        'MI_L5_L3_ratio',
        F.col('MI_dir_L5_weight') / F.col('MI_dir_L3_weight')
    )
    df = df.withColumn(
        'HH_L5_L3_ratio',
        F.col('HH_L5_weight') / F.col('HH_L3_weight')
    )

    X = df.select(feature_cols).toPandas().values
    y = df.select([
        F.when(F.col('source_device').like('%benign%'), 0)
         .when(F.col('source_device').like('%mirai%'), 1)
         .when(F.col('source_device').like('%gafgyt%'), 2)
         .otherwise(3)
    ]).toPandas().values.ravel()

    spark.stop()
    return X, y

def add_noise(X, noise_level=0.1):
    return X + np.random.normal(0, noise_level, X.shape)

def evaluate_model(model, X, y, model_type='tecsar', device='cuda', batch_size=32):
    if model_type == 'tecsar':
        model.eval()
        predictions = []

        for i in range(0, len(X), batch_size):
            batch_X = X[i:i + batch_size]
            X_tensor = torch.FloatTensor(batch_X).to(device)

            with torch.no_grad():
                outputs = model(X_tensor)
                _, batch_preds = torch.max(outputs, 1)
                predictions.extend(batch_preds.cpu().numpy())
    else:
        predictions = model.predict(X)

    return {
        'accuracy': accuracy_score(y, predictions),
        'precision': precision_score(y, predictions, average='weighted'),
        'recall': recall_score(y, predictions, average='weighted'),
        'f1': f1_score(y, predictions, average='weighted')
    }

def main():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X, y = load_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Loading pre-trained TECSAR model...")
    tecsar_model = EnhancedTECSAR(13).to(device)
    checkpoint = torch.load('best_enhanced_tecsar_model.pth')
    tecsar_model.load_state_dict(checkpoint['model_state_dict'])
    tecsar_model.eval()

    print("Training baseline models...")
    hgb = HistGradientBoostingClassifier(max_iter=100).fit(X_scaled, y)
    xgb_model = xgb.XGBClassifier(n_estimators=100).fit(X_scaled, y)

    print("Testing model robustness...")
    noise_levels = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
    results = []

    batch_size = 32

    for noise in noise_levels:
        print(f"Testing noise level: {noise}")
        X_noisy = add_noise(X_scaled, noise)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tecsar_metrics = evaluate_model(tecsar_model, X_noisy, y, 'tecsar', device, batch_size)
        hgb_metrics = evaluate_model(hgb, X_noisy, y, 'hgb')
        xgb_metrics = evaluate_model(xgb_model, X_noisy, y, 'xgb')

        results.append({
            'noise_level': noise,
            'tecsar_acc': tecsar_metrics['accuracy'],
            'hgb_acc': hgb_metrics['accuracy'],
            'xgb_acc': xgb_metrics['accuracy'],
            'tecsar_f1': tecsar_metrics['f1'],
            'hgb_f1': hgb_metrics['f1'],
            'xgb_f1': xgb_metrics['f1']
        })

        print(f"TECSAR Accuracy: {tecsar_metrics['accuracy']:.4f}")
        print(f"HGB Accuracy: {hgb_metrics['accuracy']:.4f}")
        print(f"XGBoost Accuracy: {xgb_metrics['accuracy']:.4f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv('robustness_analysis_results.csv', index=False)

    print("\nRobustness Analysis Results:")
    print(results_df.to_string(index=False))

    initial = results_df[results_df['noise_level'] == 0]
    final = results_df[results_df['noise_level'] == 0.5]

    print("\nPerformance Degradation (%):")
    for model in ['tecsar', 'hgb', 'xgb']:
        deg = ((initial[f'{model}_acc'].iloc[0] - final[f'{model}_acc'].iloc[0]) /
               initial[f'{model}_acc'].iloc[0] * 100)
        print(f"{model.upper()}: {deg:.2f}%")

if __name__ == "__main__":
    main()
