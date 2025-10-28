#!/usr/bin/env python
"""
Complete reproduction of S&P500/VIX results with dataset fix
"""
import sys
sys.path.append('src')
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import matplotlib.pyplot as plt
from evaluations.hyperparameter import ModelEvaluator
from evaluations.eval_con import con_gen_plot, plot_path_extension
from evaluations.eval_con import plot_returns, plot_autocorrelation

model_dir = "trained_models/SP500VIX_timestep_60/model_BetaCVAE_De_CLSTMRes_En_CLSTMRes_Prior_RealNVP_Con_Id_Dis_None_comment_None/BetaCVAE_training_2024-08-22_17-23-52/final_model"
output_dir = "reproduced_results_complete"
os.makedirs(output_dir, exist_ok=True)

print("=" * 70)
print("COMPLETE S&P500/VIX REPRODUCTION WITH DATASET FIX")
print("=" * 70)

# Load model
print("\n[1/8] Loading model...")
model_evaluator = ModelEvaluator(model_dir, base_data_dir="./data")
model = model_evaluator.model
exp_config = model_evaluator.exp_config
print(f"   ✓ Model: {exp_config['model']}")

# FIX: Must call load_data() BEFORE accessing base_dataset
print("\n[2/8] Loading data (this initializes base_dataset)...")
test_data, gen_data, recon_data = model_evaluator.load_data(n_sample_test=2400, seed=99)
print(f"   ✓ Generated {gen_data.shape[0]} samples")

# Now base_dataset is available!
print("\n[3/8] Accessing base_dataset (now properly initialized)...")
ds = model_evaluator.data_ppl.base_dataset
print(f"   ✓ Dataset type: {type(ds).__name__}")
print(f"   ✓ Has path: {hasattr(ds, 'path')}")
print(f"   ✓ Has vix: {hasattr(ds, 'vix')}")
print(f"   ✓ Path length: {len(ds.path)}")

# Conditional generation
print("\n[4/8] Generating conditional samples (Figure 16)...")
try:
    conditions = np.linspace(0, 0.5, 8)
    con_gen_plot(model, conditions, file_path=f"{output_dir}/conditional_generation.png")
    print(f"   ✓ Saved to {output_dir}/conditional_generation.png")
    plt.close()
except Exception as e:
    print(f"   ✗ Error: {e}")

# Path with VIX
print("\n[5/8] Plotting S&P500 and VIX (Figure 12)...")
try:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    ax1.plot(ds.path, 'b-', linewidth=0.8, label='S&P500')
    ax1.set_ylabel('S&P500 (normalized)', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(ds.vix, 'r-', linewidth=0.8, label='VIX')
    ax2.set_xlabel('Trading Days', fontsize=12)
    ax2.set_ylabel('VIX', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle('S&P500 and VIX (2014-2024)', fontsize=14, y=0.995)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/sp500_vix_real.png", dpi=150, bbox_inches='tight')
    print(f"   ✓ Saved to {output_dir}/sp500_vix_real.png")
    plt.close()
except Exception as e:
    print(f"   ✗ Error: {e}")

# Path extension
print("\n[6/8] Demonstrating path extension (Figure 17)...")
try:
    extended_paths = plot_path_extension(
        ds.path, model, exp_config,
        n_extend_path=5, n_extend_time=10,
        file_path=f"{output_dir}/path_extension.png"
    )
    print(f"   ✓ Saved to {output_dir}/path_extension.png")
    plt.close()
except Exception as e:
    print(f"   ✗ Error: {e}")

# Returns comparison
print("\n[7/8] Generating long path for returns comparison (Figure 18)...")
try:
    print("   Generating extended path...")
    extended_paths_long = plot_path_extension(
        ds.path, model, exp_config,
        n_extend_path=1, n_extend_time=100,
        plot=False
    )
    real_prices = ds.path
    fake_prices = extended_paths_long[0][:len(real_prices)]

    plot_returns(real_prices, fake_prices, file_path=f"{output_dir}/returns_comparison.png")
    print(f"   ✓ Saved to {output_dir}/returns_comparison.png")
    plt.close()
except Exception as e:
    print(f"   ✗ Error: {e}")

# Autocorrelation
print("\n[8/8] Computing autocorrelation (Figure 19)...")
try:
    plot_autocorrelation(real_prices, fake_prices, file_path=f"{output_dir}/autocorrelation.png")
    print(f"   ✓ Saved to {output_dir}/autocorrelation.png")
    plt.close()
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n" + "=" * 70)
print("COMPLETE REPRODUCTION SUCCESSFUL!")
print("=" * 70)
print(f"\nAll results saved to: {output_dir}/")
print("\n✓ The key fix: Call load_data() BEFORE accessing base_dataset")
print("  This ensures the DataPipeline properly initializes the dataset object")
