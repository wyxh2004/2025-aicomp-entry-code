#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import torch

# 导入主模块
from main import train, plot_battery_predictions_with_insets, get_train_test, Battery_list, Battery, Rated_Capacity

def main():
    """主函数：解析命令行参数并运行电池容量预测"""
    parser = argparse.ArgumentParser(description='电池容量预测模型')
    
    # 添加命令行参数
    parser.add_argument('--feature_size', type=int, default=29, help='特征窗口大小')
    parser.add_argument('--K', type=int, default=30, help='输入通道数')
    parser.add_argument('--lr', type=float, default=2e-3, help='学习率')
    parser.add_argument('--batch_size', type=int, default=128, help='批次大小')
    parser.add_argument('--epochs', type=int, default=500, help='最大训练轮数')
    parser.add_argument('--seed', type=int, default=10, help='随机种子')
    parser.add_argument('--predict_steps', type=int, default=1, help='预测步数')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--drop', type=float, default=0.0, help='Dropout比例')
    parser.add_argument('--aggregate', type=str, default='tail_mean', choices=['last', 'tail_mean'], help='结果聚合方式')
    parser.add_argument('--tail_k', type=int, default=5, help='尾部均值窗口大小')
    parser.add_argument('--output_dir', type=str, default='./target', help='输出目录')
    parser.add_argument('--no_cuda', action='store_true', help='禁用CUDA')
    
    args = parser.parse_args()
    
    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'picture'), exist_ok=True)
    
    # 设置设备
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device('cuda:0' if use_cuda else 'cpu')
    print(f"使用设备: {device}")
    
    # 运行训练
    print(f'正在训练模型，聚合方式: {args.aggregate} ' + (f'(k={args.tail_k})' if args.aggregate == 'tail_mean' else ''))
    fixed_scores, final_results, last_results, battery_times = train(
        heads=4,  # 固定头数
        lr=args.lr,
        feature_size=args.feature_size,
        feature_num=1,  # 固定特征数
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        seed=args.seed,
        drop=args.drop,
        metric='all',
        device=device,
        K=args.K,
        predict_steps=args.predict_steps,
        batch_size=args.batch_size,
        aggregate=args.aggregate,
        tail_k=args.tail_k
    )
    
    # 生成图表
    # A) 尾部均值图
    if args.aggregate == 'tail_mean':
        predictions_tail = {'模型(尾部均值)': [s for s in final_results]}
        save_path = os.path.join(args.output_dir, 'picture', 'NASA_tailmean.jpg')
        plot_battery_predictions_with_insets(
            Battery_list=Battery_list,
            predictions=predictions_tail,
            get_train_test=get_train_test,
            Battery=Battery,
            feature_size=args.feature_size,
            predict_steps=args.predict_steps,
            eol_level=0.8 * Rated_Capacity,
            save_path=save_path
        )
    
    # B) 最后一轮图
    predictions_last = {'模型(最后轮次)': [s for s in last_results]}
    save_path = os.path.join(args.output_dir, 'picture', 'NASA_last.jpg')
    plot_battery_predictions_with_insets(
        Battery_list=Battery_list,
        predictions=predictions_last,
        get_train_test=get_train_test,
        Battery=Battery,
        feature_size=args.feature_size,
        predict_steps=args.predict_steps,
        eol_level=0.8 * Rated_Capacity,
        save_path=save_path
    )
    
    print("\n训练完成！图表已保存到:", args.output_dir)
    
    # 打印每个电池的性能指标
    print("\n===== 电池性能指标 =====")
    for i, battery in enumerate(Battery_list):
        if args.aggregate == 'tail_mean':
            re, mae, rmse = fixed_scores[i]
            print(f"{battery}: RE={re*100:.4f}%, MAE@norm={mae*100:.4f}%, RMSE@norm={rmse*100:.4f}%")
        else:
            re = fixed_scores[i][0]
            print(f"{battery}: RE={re*100:.4f}%")
    
    # 等待用户按键退出（在打包后的程序中很有用）
    if getattr(sys, 'frozen', False):
        input("\n按回车键退出...")

if __name__ == "__main__":
    main()