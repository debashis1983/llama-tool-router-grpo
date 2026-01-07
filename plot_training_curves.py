#!/usr/bin/env python3
"""
Generate Training Curves from GRPO Training History

Creates publication-quality plots for:
1. Reward progression
2. Loss components (total, policy, KL)
3. Reward variance (learning signal)
4. Validation vs Training reward
5. Combined dashboard

Usage:
    python plot_training_curves.py --input training_history.csv --output plots/
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path


def load_data(csv_path: str) -> pd.DataFrame:
    """Load and validate training history."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} training steps")
    print(f"Columns: {list(df.columns)}")
    return df


def smooth(values, weight=0.9):
    """Exponential moving average for smoothing."""
    smoothed = []
    last = values[0] if len(values) > 0 else 0
    for v in values:
        smoothed_val = last * weight + (1 - weight) * v
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


def plot_reward_progression(df: pd.DataFrame, output_dir: Path):
    """Plot reward over training steps."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Raw reward
    ax.plot(df['step'], df['reward'], alpha=0.3, color='blue', label='Training Reward (raw)')
    
    # Smoothed reward
    smoothed_reward = smooth(df['reward'].values, weight=0.95)
    ax.plot(df['step'], smoothed_reward, color='blue', linewidth=2, label='Training Reward (smoothed)')
    
    # Validation reward (if exists and non-zero)
    if 'val_reward' in df.columns:
        val_df = df[df['val_reward'] > 0]
        if len(val_df) > 0:
            ax.scatter(val_df['step'], val_df['val_reward'], color='red', s=50, 
                      zorder=5, label='Validation Reward')
            ax.plot(val_df['step'], val_df['val_reward'], color='red', 
                   linestyle='--', alpha=0.7, linewidth=2)
    
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('GRPO Training: Reward Progression', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    # Add final reward annotation
    final_reward = smoothed_reward[-1]
    ax.annotate(f'Final: {final_reward:.2%}', 
                xy=(df['step'].iloc[-1], final_reward),
                xytext=(df['step'].iloc[-1] - len(df)*0.15, final_reward + 0.08),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='blue'),
                color='blue')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'reward_progression.png', dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / 'reward_progression.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved: reward_progression.png/pdf")


def plot_loss_components(df: pd.DataFrame, output_dir: Path):
    """Plot loss components over training."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Total Loss
    ax = axes[0]
    ax.plot(df['step'], df['loss'], alpha=0.3, color='purple')
    ax.plot(df['step'], smooth(df['loss'].values, 0.95), color='purple', linewidth=2)
    ax.set_xlabel('Training Step', fontsize=11)
    ax.set_ylabel('Total Loss', fontsize=11)
    ax.set_title('Total Loss', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Policy Loss
    ax = axes[1]
    ax.plot(df['step'], df['policy_loss'], alpha=0.3, color='green')
    ax.plot(df['step'], smooth(df['policy_loss'].values, 0.95), color='green', linewidth=2)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax.set_xlabel('Training Step', fontsize=11)
    ax.set_ylabel('Policy Loss', fontsize=11)
    ax.set_title('Policy Loss (negative = learning)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # KL Loss
    ax = axes[2]
    ax.plot(df['step'], df['kl_loss'], alpha=0.3, color='orange')
    ax.plot(df['step'], smooth(df['kl_loss'].values, 0.95), color='orange', linewidth=2)
    ax.set_xlabel('Training Step', fontsize=11)
    ax.set_ylabel('KL Divergence', fontsize=11)
    ax.set_title('KL Divergence (drift from reference)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('GRPO Training: Loss Components', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'loss_components.png', dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / 'loss_components.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved: loss_components.png/pdf")


def plot_reward_variance(df: pd.DataFrame, output_dir: Path):
    """Plot reward standard deviation - indicator of learning signal."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Raw
    ax.plot(df['step'], df['reward_std'], alpha=0.3, color='teal')
    
    # Smoothed
    smoothed = smooth(df['reward_std'].values, 0.95)
    ax.plot(df['step'], smoothed, color='teal', linewidth=2, label='Reward Std (smoothed)')
    
    # Fill area
    ax.fill_between(df['step'], 0, df['reward_std'], alpha=0.2, color='teal')
    
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Reward Standard Deviation', fontsize=12)
    ax.set_title('GRPO Training: Reward Variance (Learning Signal Strength)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add explanation
    ax.text(0.02, 0.98, 'Higher variance = stronger learning signal\nZero variance = no gradient', 
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'reward_variance.png', dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / 'reward_variance.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved: reward_variance.png/pdf")


def plot_training_dashboard(df: pd.DataFrame, output_dir: Path):
    """Create comprehensive training dashboard."""
    fig = plt.figure(figsize=(16, 12))
    
    # Create grid
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.25)
    
    # 1. Reward Progression (top, full width)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(df['step'], df['reward'], alpha=0.2, color='blue')
    ax1.plot(df['step'], smooth(df['reward'].values, 0.95), color='blue', linewidth=2, label='Training')
    
    if 'val_reward' in df.columns:
        val_df = df[df['val_reward'] > 0]
        if len(val_df) > 0:
            ax1.scatter(val_df['step'], val_df['val_reward'], color='red', s=60, zorder=5, label='Validation')
            ax1.plot(val_df['step'], val_df['val_reward'], color='red', linestyle='--', linewidth=2, alpha=0.7)
    
    ax1.set_xlabel('Training Step', fontsize=11)
    ax1.set_ylabel('Reward', fontsize=11)
    ax1.set_title('Reward Progression', fontsize=13, fontweight='bold')
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)
    
    # Final accuracy annotation
    final_reward = smooth(df['reward'].values, 0.95)[-1]
    ax1.annotate(f'Final: {final_reward:.1%}', 
                xy=(df['step'].iloc[-1], final_reward),
                xytext=(df['step'].iloc[-1] - len(df)*0.12, final_reward - 0.12),
                fontsize=12, fontweight='bold', color='blue',
                arrowprops=dict(arrowstyle='->', color='blue'))
    
    # 2. Total Loss
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(df['step'], df['loss'], alpha=0.2, color='purple')
    ax2.plot(df['step'], smooth(df['loss'].values, 0.95), color='purple', linewidth=2)
    ax2.set_xlabel('Training Step', fontsize=11)
    ax2.set_ylabel('Loss', fontsize=11)
    ax2.set_title('Total Loss', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. Policy Loss
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(df['step'], df['policy_loss'], alpha=0.2, color='green')
    ax3.plot(df['step'], smooth(df['policy_loss'].values, 0.95), color='green', linewidth=2)
    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5, label='Zero line')
    ax3.set_xlabel('Training Step', fontsize=11)
    ax3.set_ylabel('Policy Loss', fontsize=11)
    ax3.set_title('Policy Loss', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. KL Divergence
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.plot(df['step'], df['kl_loss'], alpha=0.2, color='orange')
    ax4.plot(df['step'], smooth(df['kl_loss'].values, 0.95), color='orange', linewidth=2)
    ax4.set_xlabel('Training Step', fontsize=11)
    ax4.set_ylabel('KL Divergence', fontsize=11)
    ax4.set_title('KL Divergence', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Reward Variance
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.plot(df['step'], df['reward_std'], alpha=0.2, color='teal')
    ax5.plot(df['step'], smooth(df['reward_std'].values, 0.95), color='teal', linewidth=2)
    ax5.fill_between(df['step'], 0, df['reward_std'], alpha=0.2, color='teal')
    ax5.set_xlabel('Training Step', fontsize=11)
    ax5.set_ylabel('Reward Std', fontsize=11)
    ax5.set_title('Reward Variance (Learning Signal)', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # Main title
    fig.suptitle('GRPO Training Dashboard: LLaMA 1B Tool Router', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.savefig(output_dir / 'training_dashboard.png', dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / 'training_dashboard.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved: training_dashboard.png/pdf")


def plot_epoch_comparison(df: pd.DataFrame, output_dir: Path, steps_per_epoch: int = 2500):
    """Compare metrics across epochs."""
    
    # Determine epochs
    df['epoch'] = df['step'] // steps_per_epoch + 1
    n_epochs = df['epoch'].max()
    
    if n_epochs < 2:
        print("Skipping epoch comparison (only 1 epoch)")
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, n_epochs))
    
    # Reward by epoch
    ax = axes[0]
    for epoch in range(1, n_epochs + 1):
        epoch_df = df[df['epoch'] == epoch]
        epoch_steps = range(len(epoch_df))
        smoothed = smooth(epoch_df['reward'].values, 0.9)
        ax.plot(epoch_steps, smoothed, color=colors[epoch-1], 
               linewidth=2, label=f'Epoch {epoch}')
    ax.set_xlabel('Step within Epoch', fontsize=11)
    ax.set_ylabel('Reward', fontsize=11)
    ax.set_title('Reward by Epoch', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Loss by epoch
    ax = axes[1]
    for epoch in range(1, n_epochs + 1):
        epoch_df = df[df['epoch'] == epoch]
        epoch_steps = range(len(epoch_df))
        smoothed = smooth(epoch_df['loss'].values, 0.9)
        ax.plot(epoch_steps, smoothed, color=colors[epoch-1], 
               linewidth=2, label=f'Epoch {epoch}')
    ax.set_xlabel('Step within Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_title('Loss by Epoch', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Average metrics per epoch (bar chart)
    ax = axes[2]
    epoch_means = df.groupby('epoch')['reward'].mean()
    bars = ax.bar(epoch_means.index, epoch_means.values, color=colors, edgecolor='black')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Average Reward', fontsize=11)
    ax.set_title('Average Reward per Epoch', fontsize=12, fontweight='bold')
    ax.set_xticks(range(1, n_epochs + 1))
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars, epoch_means.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
               f'{val:.1%}', ha='center', fontsize=11, fontweight='bold')
    
    plt.suptitle('GRPO Training: Epoch Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'epoch_comparison.png', dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / 'epoch_comparison.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved: epoch_comparison.png/pdf")


def plot_learning_dynamics(df: pd.DataFrame, output_dir: Path):
    """Analyze learning dynamics - when does the model learn most?"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Rolling improvement rate
    ax = axes[0]
    window = 100
    reward_diff = df['reward'].diff().rolling(window=window).mean()
    ax.plot(df['step'], reward_diff, color='blue', linewidth=1.5)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax.fill_between(df['step'], 0, reward_diff, 
                    where=(reward_diff > 0), alpha=0.3, color='green', label='Improving')
    ax.fill_between(df['step'], 0, reward_diff, 
                    where=(reward_diff < 0), alpha=0.3, color='red', label='Declining')
    ax.set_xlabel('Training Step', fontsize=11)
    ax.set_ylabel(f'Reward Change (rolling {window})', fontsize=11)
    ax.set_title('Learning Rate Over Time', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Reward vs KL tradeoff
    ax = axes[1]
    scatter = ax.scatter(df['kl_loss'], df['reward'], 
                        c=df['step'], cmap='viridis', alpha=0.5, s=10)
    ax.set_xlabel('KL Divergence', fontsize=11)
    ax.set_ylabel('Reward', fontsize=11)
    ax.set_title('Reward vs KL Divergence Tradeoff', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Training Step', fontsize=10)
    
    plt.suptitle('GRPO Training: Learning Dynamics', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'learning_dynamics.png', dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / 'learning_dynamics.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved: learning_dynamics.png/pdf")


def generate_summary_stats(df: pd.DataFrame, output_dir: Path):
    """Generate summary statistics."""
    
    stats = {
        'Total Steps': len(df),
        'Final Reward (smoothed)': smooth(df['reward'].values, 0.95)[-1],
        'Best Reward': df['reward'].max(),
        'Final Loss': df['loss'].iloc[-1],
        'Avg Policy Loss': df['policy_loss'].mean(),
        'Avg KL Loss': df['kl_loss'].mean(),
        'Avg Reward Std': df['reward_std'].mean(),
    }
    
    if 'val_reward' in df.columns:
        val_df = df[df['val_reward'] > 0]
        if len(val_df) > 0:
            stats['Final Val Reward'] = val_df['val_reward'].iloc[-1]
            stats['Best Val Reward'] = val_df['val_reward'].max()
    
    # Print stats
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    for key, value in stats.items():
        if isinstance(value, float):
            if 'Reward' in key:
                print(f"{key}: {value:.2%}")
            else:
                print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    print("="*50)
    
    # Save to file
    with open(output_dir / 'training_summary.txt', 'w') as f:
        f.write("GRPO TRAINING SUMMARY\n")
        f.write("="*50 + "\n\n")
        for key, value in stats.items():
            if isinstance(value, float):
                if 'Reward' in key:
                    f.write(f"{key}: {value:.2%}\n")
                else:
                    f.write(f"{key}: {value:.4f}\n")
            else:
                f.write(f"{key}: {value}\n")
    
    print(f"Saved: training_summary.txt")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="Generate GRPO training curves")
    parser.add_argument("--input", "-i", type=str, default="training_history.csv",
                        help="Path to training_history.csv")
    parser.add_argument("--output", "-o", type=str, default="plots",
                        help="Output directory for plots")
    parser.add_argument("--steps-per-epoch", type=int, default=2500,
                        help="Steps per epoch (for epoch comparison)")
    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    df = load_data(args.input)
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 10
    
    # Generate all plots
    print("\nGenerating plots...")
    plot_reward_progression(df, output_dir)
    plot_loss_components(df, output_dir)
    plot_reward_variance(df, output_dir)
    plot_training_dashboard(df, output_dir)
    plot_epoch_comparison(df, output_dir, args.steps_per_epoch)
    plot_learning_dynamics(df, output_dir)
    
    # Summary stats
    generate_summary_stats(df, output_dir)
    
    print(f"\n✅ All plots saved to: {output_dir}/")
    print("\nGenerated files:")
    for f in sorted(output_dir.glob("*")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()