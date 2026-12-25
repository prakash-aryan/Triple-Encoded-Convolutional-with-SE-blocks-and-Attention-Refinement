import os
import time
import torch
import numpy as np
from typing import List, Dict
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from pyspark.sql import SparkSession, functions as F
from proposed_model import EnhancedTECSAR
from captum.attr import IntegratedGradients, LayerConductance, LayerIntegratedGradients

os.environ['JAVA_HOME'] = '/usr/lib/jvm/java-17-openjdk-amd64'
os.environ['PYSPARK_PYTHON'] = '/usr/bin/python3'

class IntegratedGradientsAnalyzer:
    def __init__(self, model, feature_names: List[str], device: str = 'cuda'):
        self.model = model
        self.feature_names = feature_names
        self.device = device
        self.ig = IntegratedGradients(model)

    def analyze(self, test_data: torch.Tensor, target: torch.Tensor) -> Dict:
        self.model.eval()
        test_data = test_data.to(self.device)
        target = target.to(self.device)

        attributions = self.ig.attribute(test_data, target=target, n_steps=50)
        attributions = attributions.cpu().detach().numpy()
        mean_importances = np.abs(attributions).mean(0)

        return {
            'attributions': attributions,
            'mean_importance': mean_importances
        }

class LayerConductanceAnalyzer:
    def __init__(self, model, layer_name: str, device: str = 'cuda'):
        self.model = model
        self.layer_name = layer_name
        self.device = device
        self.layer = self.get_layer_by_name(layer_name)
        self.conductance = LayerConductance(model, self.layer)

    def analyze(self, test_data: torch.Tensor, target: torch.Tensor) -> Dict:
        self.model.eval()
        test_data = test_data.to(self.device)
        target = target.to(self.device)

        attributions = self.conductance.attribute(test_data, target=target)
        attributions = attributions.cpu().detach().numpy()
        mean_attributions = attributions.mean(axis=(1, 2))

        return {
            'layer_name': self.layer_name,
            'attributions': mean_attributions,
            'mean_contribution': mean_attributions.mean(),
            'std_contribution': mean_attributions.std()
        }

    def get_layer_by_name(self, layer_name: str):
        for name, module in self.model.named_modules():
            if name == layer_name:
                return module
        raise ValueError(f"Layer {layer_name} not found in the model.")

class LayerIntegratedGradientsAnalyzer:
    def __init__(self, model, layer_name: str, device: str = 'cuda'):
        self.model = model
        self.layer_name = layer_name
        self.device = device
        self.layer = self.get_layer_by_name(layer_name)
        self.layer_ig = LayerIntegratedGradients(model, self.layer)

    def analyze(self, test_data: torch.Tensor, target: torch.Tensor) -> Dict:
        self.model.eval()
        test_data = test_data.to(self.device)
        target = target.to(self.device)

        attributions = self.layer_ig.attribute(test_data, target=target, n_steps=50)
        attributions = attributions.cpu().detach().numpy()
        mean_attributions = attributions.mean(axis=(1, 2))

        return {
            'layer_name': self.layer_name,
            'attributions': mean_attributions,
            'mean_attribution': mean_attributions.mean(),
            'std_attribution': mean_attributions.std()
        }

    def get_layer_by_name(self, layer_name: str):
        for name, module in self.model.named_modules():
            if name == layer_name:
                return module
        raise ValueError(f"Layer {layer_name} not found in the model.")

def analyze_interpretability(model, test_loader, feature_names, device):
    print("Starting interpretability analysis...")
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    results_dir = f'xai_results_{timestamp}'
    os.makedirs(results_dir, exist_ok=True)

    test_batch = next(iter(test_loader))
    test_data, test_target = test_batch

    print("Running Integrated Gradients analysis...")
    ig_analyzer = IntegratedGradientsAnalyzer(model, feature_names, device)
    ig_results = ig_analyzer.analyze(test_data, test_target)

    layer_names = ['conv_blocks.0', 'conv_blocks.1', 'conv_blocks.2']
    lc_results = []
    lig_results = []

    for layer_name in layer_names:
        print(f"Running Layer Conductance analysis for layer: {layer_name}")
        lc_analyzer = LayerConductanceAnalyzer(model, layer_name, device)
        lc_result = lc_analyzer.analyze(test_data, test_target)
        lc_results.append(lc_result)

        print(f"Running Layer Integrated Gradients analysis for layer: {layer_name}")
        lig_analyzer = LayerIntegratedGradientsAnalyzer(model, layer_name, device)
        lig_result = lig_analyzer.analyze(test_data, test_target)
        lig_results.append(lig_result)

    save_results_to_csv(ig_results, lc_results, lig_results, feature_names, results_dir, timestamp)

    return {
        'ig_results': ig_results,
        'lc_results': lc_results,
        'lig_results': lig_results
    }

def save_results_to_csv(ig_results, lc_results, lig_results, feature_names, results_dir, timestamp):
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Integrated_Gradients_Importance': ig_results['mean_importance']
    })
    feature_importance_df.to_csv(f'{results_dir}/feature_importance.csv', index=False)

    layer_conductance_df = pd.DataFrame([{
        'Layer': result['layer_name'],
        'Mean_Contribution': result['mean_contribution'],
        'Std_Contribution': result['std_contribution']
    } for result in lc_results])
    layer_conductance_df.to_csv(f'{results_dir}/layer_conductance.csv', index=False)

    layer_ig_df = pd.DataFrame([{
        'Layer': result['layer_name'],
        'Mean_Attribution': result['mean_attribution'],
        'Std_Attribution': result['std_attribution']
    } for result in lig_results])
    layer_ig_df.to_csv(f'{results_dir}/layer_integrated_gradients.csv', index=False)

    summary_df = pd.DataFrame({
        'Metric': ['Feature_Importance', 'Layer_Conductance', 'Layer_IG'],
        'Mean_Impact': [
            ig_results['mean_importance'].mean(),
            np.mean([r['mean_contribution'] for r in lc_results]),
            np.mean([r['mean_attribution'] for r in lig_results])
        ],
        'Std_Impact': [
            ig_results['mean_importance'].std(),
            np.mean([r['std_contribution'] for r in lc_results]),
            np.mean([r['std_attribution'] for r in lig_results])
        ]
    })
    summary_df.to_csv(f'{results_dir}/analysis_summary.csv', index=False)

def main():
    print("Initializing analysis...")
    spark = SparkSession.builder \
        .appName("TECSAR Analysis") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    feature_cols = [
        'MI_dir_L5_weight', 'HH_L5_weight', 'HpHp_L5_weight',
        'MI_L5_L3_ratio', 'HH_L5_L3_ratio', 'MI_dir_L5_variance',
        'HH_L5_std', 'HH_jit_L5_weight', 'HH_jit_L5_variance',
        'HH_L5_magnitude', 'HH_L5_radius', 'HH_L5_covariance',
        'HH_L5_pcc'
    ]

    try:
        print("Loading and preprocessing data...")
        df_spark = spark.read.csv('combined_data.csv', header=True, inferSchema=True)

        df_spark = df_spark.withColumn(
            'MI_L5_L3_ratio',
            F.col('MI_dir_L5_weight') / F.col('MI_dir_L3_weight')
        )
        df_spark = df_spark.withColumn(
            'HH_L5_L3_ratio',
            F.col('HH_L5_weight') / F.col('HH_L3_weight')
        )

        X = df_spark.select(feature_cols).toPandas().values
        y = df_spark.select([
            F.when(F.col('source_device').like('%benign%'), 0)
             .when(F.col('source_device').like('%mirai%'), 1)
             .when(F.col('source_device').like('%gafgyt%'), 2)
             .otherwise(3)
        ]).toPandas().values.ravel()

        print("Splitting and scaling data...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        test_dataset = TensorDataset(torch.FloatTensor(X_test_scaled), torch.LongTensor(y_test))
        test_loader = DataLoader(test_dataset, batch_size=256, pin_memory=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        print("Loading model...")
        model = EnhancedTECSAR(input_features=len(feature_cols))
        checkpoint = torch.load('best_enhanced_tecsar_model.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()

        print("Running interpretability analysis...")
        results = analyze_interpretability(
            model=model,
            test_loader=test_loader,
            feature_names=feature_cols,
            device=device
        )

        layer_names = ['conv_blocks.0', 'conv_blocks.1', 'conv_blocks.2']
        correlations = []
        for idx, layer in enumerate(layer_names):
            lc_data = results['lc_results'][idx]['attributions']
            lig_data = results['lig_results'][idx]['attributions']
            corr = np.corrcoef(lc_data, lig_data)[0,1]
            correlations.append({
                'layer': f'Layer {idx+1}',
                'correlation': corr
            })

        corr_df = pd.DataFrame(correlations)
        temporal_data = pd.DataFrame()
        for idx, layer in enumerate(layer_names):
            temporal_data[f'Layer_{idx+1}_Conductance'] = results['lc_results'][idx]['attributions']
            temporal_data[f'Layer_{idx+1}_IntGrad'] = results['lig_results'][idx]['attributions']

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_dir = f'xai_results_{timestamp}'
        os.makedirs(results_dir, exist_ok=True)

        corr_df.to_csv(f'{results_dir}/layer_correlations.csv', index=False)

        temporal_data.to_csv(f'{results_dir}/temporal_analysis.csv', index=False)

        feature_importance = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': results['ig_results']['mean_importance']
        }).sort_values('Importance', ascending=False)
        feature_importance.to_csv(f'{results_dir}/feature_importance.csv', index=False)

        layer_metrics = pd.DataFrame([
            {
                'Layer': layer,
                'Mean_Conductance': results['lc_results'][idx]['mean_contribution'],
                'Std_Conductance': results['lc_results'][idx]['std_contribution'],
                'Mean_IntGrad': results['lig_results'][idx]['mean_attribution'],
                'Std_IntGrad': results['lig_results'][idx]['std_attribution']
            }
            for idx, layer in enumerate(layer_names)
        ])
        layer_metrics.to_csv(f'{results_dir}/layer_metrics.csv', index=False)

        print(f"Analysis completed successfully. Results saved in {results_dir}")

    except Exception as e:
        print(f"Error occurred: {str(e)}")
        raise

    finally:
        spark.stop()

if __name__ == "__main__":
    main()
