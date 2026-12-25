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
from pyspark.sql import SparkSession, functions as F
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

spark = SparkSession.builder \
    .appName("Computational Analysis") \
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

class SimpleRNN(nn.Module):
    def __init__(self, input_features):
        super(SimpleRNN, self).__init__()

        self.rnn = nn.LSTM(input_features, 128, num_layers=2, batch_first=True, dropout=0.2)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        _, (hidden, _) = self.rnn(x)
        x = hidden[-1]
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

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.01, random_state=42)

    return X_test, y_test


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def measure_inference_time(model, data_loader, device, num_runs=100):
    model.eval()
    times = []

    with torch.no_grad():
        for _ in range(num_runs):
            for inputs, _ in data_loader:
                inputs = inputs.to(device)

                if len(times) == 0:
                    _ = model(inputs)
                    if device.type == 'cuda':
                        torch.cuda.synchronize()

                start = time.perf_counter()
                _ = model(inputs)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end = time.perf_counter()

                times.append((end - start) * 1000)

                if len(times) >= num_runs:
                    break
            if len(times) >= num_runs:
                break

    return np.mean(times), np.std(times)

def measure_memory_usage(model, batch_size, input_features, device):
    if device.type != 'cuda':
        return 0

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    model.eval()
    dummy_input = torch.randn(batch_size, input_features).to(device)

    with torch.no_grad():
        _ = model(dummy_input)

    memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    torch.cuda.empty_cache()

    return memory_mb

def estimate_flops(model, input_features):
    total_flops = 0

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            in_features = module.in_features
            out_features = module.out_features
            flops = 2 * in_features * out_features
            total_flops += flops
        elif isinstance(module, nn.Conv1d):
            in_channels = module.in_channels
            out_channels = module.out_channels
            kernel_size = module.kernel_size[0]
            flops = 2 * in_channels * out_channels * kernel_size
            total_flops += flops

    return total_flops

def measure_throughput(model, data_loader, device):
    model.eval()

    total_samples = 0
    start_time = time.time()

    with torch.no_grad():
        for inputs, _ in data_loader:
            inputs = inputs.to(device)
            _ = model(inputs)
            total_samples += inputs.size(0)

            if time.time() - start_time > 5:
                break

    elapsed = time.time() - start_time
    throughput = total_samples / elapsed

    return throughput


def main():
    print("="*80)
    print("COMPUTATIONAL EFFICIENCY ANALYSIS")
    print("="*80)
    print()

    gpu_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_device = torch.device("cpu")

    print(f"GPU Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
    print(f"CPU Device: Available")
    print()

    print("Loading test data...")
    X_test, y_test = load_data()
    print(f"Loaded {len(X_test):,} test samples\n")

    print("Loading models...")
    tecsar = EnhancedTECSAR(input_features=13).to(gpu_device)
    checkpoint = torch.load('best_enhanced_tecsar_model.pth')
    tecsar.load_state_dict(checkpoint['model_state_dict'])

    cnn = SimpleCNN(input_features=13).to(gpu_device)
    rnn = SimpleRNN(input_features=13).to(gpu_device)
    print("Loaded all models\n")

    models = {
        'TECSAR': tecsar,
        'CNN': cnn,
        'RNN': rnn
    }

    results = []

    print("="*60)
    print("MODEL SIZE ANALYSIS")
    print("="*60)

    for name, model in models.items():
        total_params, trainable_params = count_parameters(model)
        model_size_mb = total_params * 4 / (1024 ** 2)

        print(f"\n{name}:")
        print(f"  Total Parameters: {total_params:,}")
        print(f"  Trainable Parameters: {trainable_params:,}")
        print(f"  Model Size: {model_size_mb:.2f} MB")

        results.append({
            'model': name,
            'metric': 'parameters',
            'value': total_params,
            'unit': 'count'
        })
        results.append({
            'model': name,
            'metric': 'model_size',
            'value': model_size_mb,
            'unit': 'MB'
        })

    print("\n" + "="*60)
    print("FLOPS ANALYSIS")
    print("="*60)

    for name, model in models.items():
        flops = estimate_flops(model, input_features=13)
        mflops = flops / 1e6

        print(f"\n{name}:")
        print(f"  Estimated FLOPs: {flops:,}")
        print(f"  MFLOPs: {mflops:.2f}")

        results.append({
            'model': name,
            'metric': 'flops',
            'value': flops,
            'unit': 'ops'
        })

    print("\n" + "="*60)
    print("INFERENCE LATENCY ANALYSIS (GPU)")
    print("="*60)

    batch_sizes = [1, 32, 64, 128, 256]

    latency_results = []

    for batch_size in batch_sizes:
        print(f"\nBatch size: {batch_size}")

        test_dataset = TensorDataset(torch.FloatTensor(X_test[:10000]), torch.LongTensor(y_test[:10000]))
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        for name, model in models.items():
            mean_time, std_time = measure_inference_time(model, test_loader, gpu_device, num_runs=50)
            time_per_sample = mean_time / batch_size

            print(f"  {name}: {mean_time:.3f}±{std_time:.3f} ms/batch, {time_per_sample:.4f} ms/sample")

            latency_results.append({
                'model': name,
                'batch_size': batch_size,
                'latency_ms': mean_time,
                'latency_per_sample_ms': time_per_sample
            })

    print("\n" + "="*60)
    print("MEMORY USAGE ANALYSIS (GPU)")
    print("="*60)

    for batch_size in [1, 32, 128, 256, 512]:
        print(f"\nBatch size: {batch_size}")

        for name, model in models.items():
            memory_mb = measure_memory_usage(model, batch_size, 13, gpu_device)
            print(f"  {name}: {memory_mb:.2f} MB")

            results.append({
                'model': name,
                'metric': f'memory_bs{batch_size}',
                'value': memory_mb,
                'unit': 'MB'
            })

    print("\n" + "="*60)
    print("THROUGHPUT ANALYSIS (Samples/Second)")
    print("="*60)

    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    print("\nGPU:")
    for name, model in models.items():
        throughput = measure_throughput(model, test_loader, gpu_device)
        print(f"  {name}: {throughput:,.0f} samples/sec")

        results.append({
            'model': name,
            'metric': 'throughput_gpu',
            'value': throughput,
            'unit': 'samples/sec'
        })

    print("\nCPU:")
    for name, model in models.items():
        model_cpu = model.to(cpu_device)
        test_loader_cpu = DataLoader(test_dataset, batch_size=64, shuffle=False)
        throughput = measure_throughput(model_cpu, test_loader_cpu, cpu_device)
        print(f"  {name}: {throughput:,.0f} samples/sec")

        results.append({
            'model': name,
            'metric': 'throughput_cpu',
            'value': throughput,
            'unit': 'samples/sec'
        })

        model.to(gpu_device)

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    results_df = pd.DataFrame(results)
    results_df.to_csv(f'computational_analysis_results_{timestamp}.csv', index=False)

    latency_df = pd.DataFrame(latency_results)
    latency_df.to_csv(f'computational_analysis_latency_{timestamp}.csv', index=False)

    print("\n" + "="*80)
    print("SUMMARY COMPARISON TABLE")
    print("="*80)

    summary_metrics = ['parameters', 'model_size', 'flops', 'throughput_gpu']
    summary_data = results_df[results_df['metric'].isin(summary_metrics)]

    summary_pivot = summary_data.pivot(index='metric', columns='model', values='value')
    print("\n", summary_pivot.to_string())

    print(f"\nSaved results: computational_analysis_results_{timestamp}.csv")
    print(f"Saved latency: computational_analysis_latency_{timestamp}.csv")

    spark.stop()

if __name__ == "__main__":
    main()
