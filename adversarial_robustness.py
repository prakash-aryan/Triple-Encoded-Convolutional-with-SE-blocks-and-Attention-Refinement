import os
os.environ['JAVA_HOME'] = '/usr/lib/jvm/java-17-openjdk-amd64'
os.environ['PYSPARK_PYTHON'] = '/usr/bin/python3'

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from pyspark.sql import SparkSession, functions as F
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

spark = SparkSession.builder \
    .appName("Adversarial Robustness") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()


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

class SimpleCNN(nn.Module):
    def __init__(self, input_features):
        super(SimpleCNN, self).__init__()

        self.input_projection = nn.Linear(input_features, 256)

        self.conv_layers = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 3)
        )

    def forward(self, x):
        x = self.input_projection(x)
        x = x.unsqueeze(2)
        x = self.conv_layers(x)
        x = self.global_avg_pool(x).squeeze(2)
        return self.classifier(x)

def load_data():
    df_spark = spark.read.csv('combined_data.csv', header=True, inferSchema=True)

    df_spark = df_spark.withColumn('MI_L5_L3_ratio', F.col('MI_dir_L5_weight') / F.col('MI_dir_L3_weight'))
    df_spark = df_spark.withColumn('HH_L5_L3_ratio', F.col('HH_L5_weight') / F.col('HH_L3_weight'))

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

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.05, random_state=42)

    return X_test, y_test


def fgsm_attack(model, inputs, labels, epsilon, device):
    inputs.requires_grad = True

    outputs = model(inputs)
    loss = nn.CrossEntropyLoss()(outputs, labels)

    model.zero_grad()
    loss.backward()

    perturbation = epsilon * inputs.grad.sign()
    adversarial_inputs = inputs + perturbation

    return adversarial_inputs.detach()

def pgd_attack(model, inputs, labels, epsilon, alpha, num_iter, device):
    adversarial_inputs = inputs.clone().detach()

    for _ in range(num_iter):
        adversarial_inputs.requires_grad = True

        outputs = model(adversarial_inputs)
        loss = nn.CrossEntropyLoss()(outputs, labels)

        model.zero_grad()
        loss.backward()

        perturbation = alpha * adversarial_inputs.grad.sign()
        adversarial_inputs = adversarial_inputs.detach() + perturbation

        perturbation_total = adversarial_inputs - inputs
        perturbation_total = torch.clamp(perturbation_total, -epsilon, epsilon)
        adversarial_inputs = inputs + perturbation_total

    return adversarial_inputs.detach()


def evaluate_clean(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return 100. * correct / total

def evaluate_fgsm(model, test_loader, device, epsilon):
    model.eval()
    correct = 0
    total = 0

    for inputs, labels in tqdm(test_loader, desc=f'FGSM ε={epsilon}'):
        inputs, labels = inputs.to(device), labels.to(device)

        adversarial_inputs = fgsm_attack(model, inputs, labels, epsilon, device)

        with torch.no_grad():
            outputs = model(adversarial_inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return 100. * correct / total

def evaluate_pgd(model, test_loader, device, epsilon, alpha, num_iter):
    model.eval()
    correct = 0
    total = 0

    for inputs, labels in tqdm(test_loader, desc=f'PGD ε={epsilon}'):
        inputs, labels = inputs.to(device), labels.to(device)

        adversarial_inputs = pgd_attack(model, inputs, labels, epsilon, alpha, num_iter, device)

        with torch.no_grad():
            outputs = model(adversarial_inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return 100. * correct / total


def train_baseline(model, train_loader, device, epochs=10):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

    model.train()
    for epoch in range(epochs):
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    print("Loading test data...")
    X_test, y_test = load_data()
    print(f"Loaded {len(X_test):,} test samples\n")

    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
    test_loader = DataLoader(test_dataset, batch_size=512, num_workers=4, pin_memory=True)

    print("Loading pre-trained TECSAR model...")
    tecsar = EnhancedTECSAR(input_features=13).to(device)
    checkpoint = torch.load('best_enhanced_tecsar_model.pth')
    tecsar.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded TECSAR from epoch {checkpoint['epoch']}\n")

    print("Training baseline CNN for comparison...")
    X_train = X_test
    y_train = y_test
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=2048, shuffle=True, num_workers=4, pin_memory=True)

    cnn = SimpleCNN(input_features=13).to(device)
    train_baseline(cnn, train_loader, device, epochs=10)
    print("Trained baseline CNN\n")

    fgsm_epsilons = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3]
    pgd_configs = [
        {'epsilon': 0.01, 'alpha': 0.01, 'num_iter': 10},
        {'epsilon': 0.05, 'alpha': 0.01, 'num_iter': 10},
        {'epsilon': 0.1, 'alpha': 0.01, 'num_iter': 10},
        {'epsilon': 0.2, 'alpha': 0.02, 'num_iter': 10},
    ]

    results = []

    print("="*60)
    print("FAST GRADIENT SIGN METHOD (FGSM) ATTACKS")
    print("="*60)

    for epsilon in fgsm_epsilons:
        print(f"\nTesting with ε={epsilon}...")

        tecsar_acc = evaluate_fgsm(tecsar, test_loader, device, epsilon) if epsilon > 0 else evaluate_clean(tecsar, test_loader, device)
        cnn_acc = evaluate_fgsm(cnn, test_loader, device, epsilon) if epsilon > 0 else evaluate_clean(cnn, test_loader, device)

        results.append({
            'attack': 'FGSM',
            'epsilon': epsilon,
            'alpha': None,
            'iterations': None,
            'tecsar_accuracy': tecsar_acc,
            'cnn_accuracy': cnn_acc,
            'tecsar_drop': 100.0 - tecsar_acc if epsilon == 0 else results[0]['tecsar_accuracy'] - tecsar_acc,
            'cnn_drop': 100.0 - cnn_acc if epsilon == 0 else results[0]['cnn_accuracy'] - cnn_acc,
        })

        print(f"  TECSAR: {tecsar_acc:.2f}%")
        print(f"  CNN:    {cnn_acc:.2f}%")

    print("\n" + "="*60)
    print("PROJECTED GRADIENT DESCENT (PGD) ATTACKS")
    print("="*60)

    for config in pgd_configs:
        epsilon = config['epsilon']
        alpha = config['alpha']
        num_iter = config['num_iter']

        print(f"\nTesting with ε={epsilon}, α={alpha}, iterations={num_iter}...")

        tecsar_acc = evaluate_pgd(tecsar, test_loader, device, epsilon, alpha, num_iter)
        cnn_acc = evaluate_pgd(cnn, test_loader, device, epsilon, alpha, num_iter)

        results.append({
            'attack': 'PGD',
            'epsilon': epsilon,
            'alpha': alpha,
            'iterations': num_iter,
            'tecsar_accuracy': tecsar_acc,
            'cnn_accuracy': cnn_acc,
            'tecsar_drop': results[0]['tecsar_accuracy'] - tecsar_acc,
            'cnn_drop': results[0]['cnn_accuracy'] - cnn_acc,
        })

        print(f"  TECSAR: {tecsar_acc:.2f}%")
        print(f"  CNN:    {cnn_acc:.2f}%")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_df = pd.DataFrame(results)
    results_df.to_csv(f'adversarial_robustness_results_{timestamp}.csv', index=False)

    print("\n" + "="*80)
    print("ADVERSARIAL ROBUSTNESS SUMMARY")
    print("="*80)
    print(results_df.to_string(index=False))

    print(f"\nSaved results: adversarial_robustness_results_{timestamp}.csv")

    spark.stop()

if __name__ == "__main__":
    main()
