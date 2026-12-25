import os
os.environ['JAVA_HOME'] = '/usr/lib/jvm/java-17-openjdk-amd64'
os.environ['PYSPARK_PYTHON'] = '/usr/bin/python3'

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time
from tqdm import tqdm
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
    def __init__(self, input_features, num_classes=11):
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
            nn.Linear(128, num_classes)
        )

        self.aux_classifier = nn.Linear(256, num_classes)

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


class TransformerIDS(nn.Module):
    def __init__(self, input_features, num_classes=11, d_model=256, nhead=8, num_layers=4):
        super(TransformerIDS, self).__init__()

        self.input_projection = nn.Linear(input_features, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model))

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=d_model*4,
                                                   dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.input_projection(x).unsqueeze(1)
        x = x + self.pos_encoder[:, :1, :]
        x = self.transformer(x)
        x = x.squeeze(1)
        return self.classifier(x)


class ResidualBlock1D(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class ResNet1D(nn.Module):
    def __init__(self, input_features, num_classes=11):
        super(ResNet1D, self).__init__()

        self.input_conv = nn.Sequential(
            nn.Linear(input_features, 256),
            nn.ReLU()
        )

        self.layer1 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            ResidualBlock1D(256),
            ResidualBlock1D(256)
        )

        self.layer2 = nn.Sequential(
            nn.Conv1d(256, 512, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            ResidualBlock1D(512),
            ResidualBlock1D(512)
        )

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.input_conv(x).unsqueeze(2)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.global_pool(x).squeeze(2)
        return self.classifier(x)


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, dilation, dropout=0.2):
        super(TemporalBlock, self).__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None

    def forward(self, x):
        out = self.conv1(x)
        out = out[:, :, :-self.conv1.padding[0]] if self.conv1.padding[0] > 0 else out
        out = self.dropout1(self.relu1(self.bn1(out)))

        out = self.conv2(out)
        out = out[:, :, :-self.conv2.padding[0]] if self.conv2.padding[0] > 0 else out
        out = self.dropout2(self.relu2(self.bn2(out)))

        res = x if self.downsample is None else self.downsample(x)
        return self.relu2(out + res)

class TCN(nn.Module):
    def __init__(self, input_features, num_classes=11, num_channels=[256, 256, 512], kernel_size=3, dropout=0.2):
        super(TCN, self).__init__()

        self.input_projection = nn.Linear(input_features, num_channels[0])

        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation = 2 ** i
            in_channels = num_channels[i-1] if i > 0 else num_channels[0]
            out_channels = num_channels[i]
            layers.append(TemporalBlock(in_channels, out_channels, kernel_size, dilation, dropout))

        self.network = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(num_channels[-1], 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.input_projection(x).unsqueeze(2)
        x = self.network(x)
        x = self.global_pool(x).squeeze(2)
        return self.classifier(x)


class BiLSTMAttention(nn.Module):
    def __init__(self, input_features, num_classes=11, hidden_size=128, num_layers=2, nhead=8):
        super(BiLSTMAttention, self).__init__()

        self.lstm = nn.LSTM(input_features, hidden_size, num_layers,
                           batch_first=True, bidirectional=True, dropout=0.2)

        self.attention = nn.MultiheadAttention(hidden_size*2, nhead, dropout=0.1, batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_size*2)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size*2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        lstm_out, _ = self.lstm(x)

        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = self.layer_norm(attn_out + lstm_out)

        x = attn_out.squeeze(1)
        return self.classifier(x)


class InceptionModule1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(InceptionModule1D, self).__init__()

        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels//4, kernel_size=1),
            nn.BatchNorm1d(out_channels//4),
            nn.ReLU()
        )

        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels//4, kernel_size=1),
            nn.BatchNorm1d(out_channels//4),
            nn.ReLU(),
            nn.Conv1d(out_channels//4, out_channels//4, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels//4),
            nn.ReLU()
        )

        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels//4, kernel_size=1),
            nn.BatchNorm1d(out_channels//4),
            nn.ReLU(),
            nn.Conv1d(out_channels//4, out_channels//4, kernel_size=5, padding=2),
            nn.BatchNorm1d(out_channels//4),
            nn.ReLU()
        )

        self.branch4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, out_channels//4, kernel_size=1),
            nn.BatchNorm1d(out_channels//4),
            nn.ReLU()
        )

    def forward(self, x):
        return torch.cat([
            self.branch1(x),
            self.branch2(x),
            self.branch3(x),
            self.branch4(x)
        ], dim=1)

class Inception1D(nn.Module):
    def __init__(self, input_features, num_classes=11):
        super(Inception1D, self).__init__()

        self.input_projection = nn.Linear(input_features, 256)

        self.inception1 = InceptionModule1D(256, 256)
        self.inception2 = InceptionModule1D(256, 256)
        self.inception3 = InceptionModule1D(256, 512)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.input_projection(x).unsqueeze(2)
        x = self.inception1(x)
        x = self.inception2(x)
        x = self.inception3(x)
        x = self.global_pool(x).squeeze(2)
        return self.classifier(x)


def train_model(model, train_loader, val_loader, device, epochs=50, model_name="Model"):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_val_acc = 0
    patience_counter = 0
    patience = 10

    print(f"\nTraining {model_name}...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for inputs, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)

            if isinstance(outputs, tuple):
                main_output, aux_outputs = outputs
                loss = criterion(main_output, labels)
                for aux_out in aux_outputs:
                    loss += 0.3 * criterion(aux_out, labels)
                outputs = main_output
            else:
                loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_acc = 100. * train_correct / train_total

        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = 100. * val_correct / val_total

        print(f'  Epoch {epoch+1}: Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%')

        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), f'best_{model_name.lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")}.pth')
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f'  Early stopping at epoch {epoch+1}')
            break

    model.load_state_dict(torch.load(f'best_{model_name.lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")}.pth'))
    return model, best_val_acc


def evaluate_model(model, test_loader, device):
    model.eval()
    predictions = []
    true_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            _, preds = outputs.max(1)

            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.numpy())

    predictions = np.array(predictions)
    true_labels = np.array(true_labels)

    return {
        'accuracy': accuracy_score(true_labels, predictions),
        'precision': precision_score(true_labels, predictions, average='weighted', zero_division=0),
        'recall': recall_score(true_labels, predictions, average='weighted', zero_division=0),
        'f1': f1_score(true_labels, predictions, average='weighted', zero_division=0)
    }


def main():
    print("="*80)
    print("TECSAR vs SOTA MODELS COMPARISON (2023-2024)")
    print("="*80)
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    print("Loading N-BaIoT dataset...")
    df = pd.read_csv('combined_data.csv', nrows=1000000)

    print("Preparing data...")
    X = df.iloc[:, :-1].values.astype(np.float32)
    y = df.iloc[:, -1].values

    if y.dtype == object or y.dtype.kind not in ['i', 'u']:
        le = LabelEncoder()
        y = le.fit_transform(y)
    y = y.astype(np.int64)

    num_classes = len(np.unique(y))
    print(f"  Number of classes: {num_classes}")

    X = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))

    train_loader = DataLoader(train_dataset, batch_size=2048, shuffle=True, num_workers=8, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=2048, num_workers=4, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=2048, num_workers=4, pin_memory=True, persistent_workers=True)

    models_config = [
        {'name': 'TECSAR (linear projection)', 'model': EnhancedTECSAR(X_train.shape[1], num_classes)},
        {'name': 'Transformer-IDS', 'model': TransformerIDS(X_train.shape[1], num_classes)},
        {'name': 'ResNet-1D', 'model': ResNet1D(X_train.shape[1], num_classes)},
        {'name': 'TCN', 'model': TCN(X_train.shape[1], num_classes)},
        {'name': 'BiLSTM-Attention', 'model': BiLSTMAttention(X_train.shape[1], num_classes)},
        {'name': 'Inception-1D', 'model': Inception1D(X_train.shape[1], num_classes)}
    ]

    results = []

    print("\n" + "="*80)
    print("TRAINING ALL MODELS FROM SCRATCH")
    print("="*80)

    for config in models_config:
        print("\n" + "="*60)
        print(f"Model: {config['name']}")
        print("="*60)

        start_time = time.time()
        model = config['model'].to(device)

        model, best_val_acc = train_model(model, train_loader, val_loader, device, epochs=50, model_name=config['name'])
        training_time = time.time() - start_time

        print(f"\nEvaluating {config['name']} on test set...")
        metrics = evaluate_model(model, test_loader, device)

        metrics['model'] = config['name']
        metrics['best_val_acc'] = best_val_acc / 100
        metrics['training_time'] = training_time
        metrics['params'] = sum(p.numel() for p in model.parameters())

        results.append(metrics)

        print(f"\nTest Results for {config['name']}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        print(f"  Parameters: {metrics['params']:,}")
        print(f"  Training Time: {training_time:.1f}s")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_df = pd.DataFrame(results)
    results_df.to_csv(f'sota_comparison_results_{timestamp}.csv', index=False)

    print("\n" + "="*80)
    print("FINAL COMPARISON SUMMARY")
    print("="*80)
    print("\n", results_df[['model', 'accuracy', 'precision', 'recall', 'f1', 'params']].to_string(index=False))

    print(f"\nSaved results: sota_comparison_results_{timestamp}.csv")

    print("\n" + "="*80)
    print("COMPARISON COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
