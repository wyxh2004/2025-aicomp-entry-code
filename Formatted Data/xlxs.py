import pandas as pd
import glob
import os

def combine_csv_to_excel():
    # 获取所有CSV文件
    csv_files = glob.glob('B*.csv')
    
    # 创建一个Excel writer对象
    output_file = 'data.xlsx'
    writer = pd.ExcelWriter(output_file, engine='openpyxl')
    
    # 读取每个CSV文件并写入到不同的sheet
    for csv_file in csv_files:
        # 从文件名获取sheet名
        sheet_name = os.path.splitext(csv_file)[0]
        
        # 读取CSV文件
        df = pd.read_csv(csv_file)
        
        # 写入到Excel的不同sheet
        df.to_excel(writer, sheet_name=sheet_name, index=False)
    
    # 保存Excel文件
    writer.close()
    
    print(f"文件已保存为: {output_file}")

if __name__ == "__main__":
    combine_csv_to_excel()