import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import pandas as pd
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches
import csv

class LossTracker:
    """跟踪和可视化多组件损失函数"""
    
    def __init__(self, save_dir="./loss_plots"):
        self.save_dir = save_dir
        self.reset()
        
    def reset(self):
        """重置所有记录"""
        self.losses = defaultdict(list)
        self.epochs = []
        
    def update(self, epoch, loss_components):
        """更新损失记录
        Args:
            epoch (int): 当前轮数
            loss_components (dict): 损失组件字典，如 {'focal_mse': 0.1, 'total': 0.5}
        """
        self.epochs.append(epoch)
        for name, value in loss_components.items():
            if isinstance(value, torch.Tensor):
                value = value.item()
            self.losses[name].append(value)

    def save(self, filepath='loss_log.csv'):
        """保存所有记录的损失到 CSV 文件中"""
        if not self.losses:
            print("没有损失记录可保存。")
            return

        # 获取所有损失类型
        loss_names = sorted(self.losses.keys())

        # 写入CSV文件
        with open(filepath, mode='w', newline='') as f:
            writer = csv.writer(f)
            # 写入标题行
            writer.writerow(['epoch'] + loss_names)

            # 写入每一轮的记录
            for i, epoch in enumerate(self.epochs):
                row = [epoch] + [self.losses[name][i] for name in loss_names]
                writer.writerow(row)

        print(f"损失记录已保存至 {os.path.abspath(filepath)}")
        
    
    def plot_loss_curves(self, figsize=(15, 10), save_name="loss_curves.png"):
        """绘制损失曲线"""
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Gene Perturbation Loss Components Evolution', fontsize=16, fontweight='bold')
        
        # 颜色映射
        colors = {
            'focal_mse': '#8884d8',
            'weighted_mse': '#82ca9d', 
            'direction_loss': '#ffc658',
            'cosine_loss': '#ff7300',
            'l1_reg': '#8dd1e1',
            'total_loss': '#d62728'
        }
        
        # 1. 所有组件在一张图
        ax1 = axes[0, 0]
        for name, values in self.losses.items():
            if name != 'total_loss':
                ax1.plot(self.epochs, values, label=name.replace('_', ' ').title(), 
                        color=colors.get(name, 'gray'), linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss Value')
        ax1.set_title('Individual Loss Components')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 总损失
        ax2 = axes[0, 1]
        if 'total_loss' in self.losses:
            ax2.plot(self.epochs, self.losses['total_loss'], 
                    color=colors['total_loss'], linewidth=3)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Total Loss')
            ax2.set_title('Total Loss Evolution')
            ax2.grid(True, alpha=0.3)
        
        # 3. 最终损失比例饼图
        ax3 = axes[1, 0]
        if len(self.epochs) > 0:
            final_losses = {name: values[-1] for name, values in self.losses.items() 
                          if name != 'total_loss' and values}
            if final_losses:
                labels = [name.replace('_', ' ').title() for name in final_losses.keys()]
                values = list(final_losses.values())
                colors_pie = [colors.get(name, 'gray') for name in final_losses.keys()]
                
                wedges, texts, autotexts = ax3.pie(values, labels=labels, autopct='%1.1f%%',
                                                  colors=colors_pie, startangle=90)
                ax3.set_title('Final Loss Components Proportion')
        
        # 4. 损失减少统计
        ax4 = axes[1, 1]
        if len(self.epochs) > 1:
            reductions = {}
            for name, values in self.losses.items():
                if len(values) > 1:
                    initial = values[0]
                    final = values[-1]
                    reduction = (initial - final) / initial * 100 if initial != 0 else 0
                    reductions[name.replace('_', ' ').title()] = reduction
            
            if reductions:
                names = list(reductions.keys())
                reductions_values = list(reductions.values())
                bars = ax4.bar(names, reductions_values, 
                              color=[colors.get(name.lower().replace(' ', '_'), 'gray') for name in names])
                ax4.set_ylabel('Reduction (%)')
                ax4.set_title('Loss Reduction from Start to End')
                ax4.tick_params(axis='x', rotation=45)
                
                # 添加数值标签
                for bar, value in zip(bars, reductions_values):
                    height = bar.get_height()
                    ax4.text(bar.get_x() + bar.get_width()/2., height,
                            f'{value:.1f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_loss_heatmap(self, figsize=(12, 8), save_name="loss_heatmap.png"):
        """绘制损失热图显示训练过程中的变化模式"""
        if not self.losses or len(self.epochs) < 10:
            print("需要更多数据点来绘制热图")
            return
            
        # 准备数据
        loss_matrix = []
        loss_names = [name for name in self.losses.keys() if name != 'total_loss']
        
        # 将损失值按epoch组织成矩阵
        for name in loss_names:
            values = self.losses[name]
            # 标准化到0-1范围以便比较
            values_norm = (np.array(values) - np.min(values)) / (np.max(values) - np.min(values) + 1e-8)
            loss_matrix.append(values_norm)
        
        loss_matrix = np.array(loss_matrix)
        
        plt.figure(figsize=figsize)
        sns.heatmap(loss_matrix, 
                   xticklabels=[f"E{e}" if i % (len(self.epochs)//10) == 0 else "" 
                               for i, e in enumerate(self.epochs)],
                   yticklabels=[name.replace('_', ' ').title() for name in loss_names],
                   cmap='viridis', cbar_kws={'label': 'Normalized Loss Value'})
        
        plt.title('Loss Components Evolution Heatmap\n(Normalized per component)', fontweight='bold')
        plt.xlabel('Training Epochs')
        plt.ylabel('Loss Components')
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/{save_name}", dpi=300, bbox_inches='tight')
        plt.show()