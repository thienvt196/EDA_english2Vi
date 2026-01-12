import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import numpy as np
import os

# Cấu hình hiển thị
pd.set_option('display.max_colwidth', 100)
plt.style.use('seaborn-v0_8-whitegrid')

def load_robust_data(file_path):
    """
    Đọc file CSV một cách an toàn, xử lý lỗi format dòng (nhiều dấu phẩy)
    """
    print(f"🔄 Đang đọc file: {file_path}...")
    data = []
    header = ['english', 'vietnamese_analytics'] # Header mặc định
    
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Không tìm thấy file: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        if len(lines) > 0:
            # Xử lý header thực tế từ file nếu có
            first_line = lines[0].strip().split(',', 1)
            if len(first_line) == 2 and 'english' in first_line[0].lower():
                header = [h.strip() for h in first_line]
                lines = lines[1:] # Bỏ dòng header
            
            # Duyệt qua từng dòng dữ liệu
            for line in lines:
                line = line.strip()
                if not line: continue 
                
                # Split chỉ tại dấu phẩy ĐẦU TIÊN
                parts = line.split(',', 1)
                
                if len(parts) == 2:
                    data.append(parts)
                elif len(parts) == 1:
                    data.append([parts[0], ""])
        
        df = pd.DataFrame(data, columns=header)
        
        # Làm sạch cơ bản
        df = df.fillna("")
        for col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            
        print(f"✅ Đã load thành công {len(df):,} dòng dữ liệu.")
        return df

    except Exception as e:
        print(f"❌ Lỗi khi đọc file: {e}")
        return None

def analyze_word_types(df):
    """Phân tích loại từ dựa trên cột vietnamese_analytics"""
    print("\n" + "="*60)
    print("📚 PHÂN TÍCH LOẠI TỪ (PART OF SPEECH)")
    print("="*60)
    
    # Regex linh hoạt để bắt cả 'danh từ' (unicode tổ hợp) và 'danh từ' (dựng sẵn)
    vietnamese_patterns = {
        'Danh từ': r'danh [tT][ưừ]',
        'Động từ': r'động [tT][ưừ]|động [tT][ưừ]',
        'Tính từ': r'tính [tT][ưừ]|tính [tT][ưừ]',
        'Phó từ': r'phó [tT][ưừ]|phó [tT][ưừ]',
        'Giới từ': r'giới [tT][ưừ]|giới [tT][ưừ]',
        'Liên từ': r'liên [tT][ưừ]',
        'Thán từ': r'thán [tT][ưừ]|thán [tT][ưừ]',
    }
    
    type_counts = {}
    col_target = 'vietnamese_analytics'
    
    for word_type, pattern in vietnamese_patterns.items():
        count = df[col_target].str.contains(pattern, case=False, na=False).sum()
        if count > 0:
            type_counts[word_type] = count
    
    # Sắp xếp giảm dần
    type_counts = dict(sorted(type_counts.items(), key=lambda item: item[1], reverse=True))

    print("📊 Thống kê loại từ:")
    for k, v in type_counts.items():
        print(f"  - {k}: {v:,}")

    # Vẽ biểu đồ
    if type_counts:
        plt.figure(figsize=(14, 6))
        
        # Bar chart
        plt.subplot(1, 2, 1)
        bars = plt.bar(type_counts.keys(), type_counts.values(), color='#3498db', edgecolor='#2c3e50')
        plt.title('Phân bố các loại từ', fontsize=12, fontweight='bold')
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Pie chart
        plt.subplot(1, 2, 2)
        plt.pie(type_counts.values(), labels=type_counts.keys(), autopct='%1.1f%%', startangle=90, colors=sns.color_palette("pastel"))
        plt.title('Tỷ lệ %', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('word_types_analysis.png', dpi=300)
        print("💾 Đã lưu biểu đồ: word_types_analysis.png")
    
    return type_counts

def analyze_special_terms(df):
    """Phân tích thuật ngữ kỹ thuật và viết tắt"""
    print("\n" + "="*60)
    print("🔧 PHÂN TÍCH THUẬT NGỮ ĐẶC BIỆT")
    print("="*60)
    
    col_target = 'vietnamese_analytics'
    
    # 1. Thuật ngữ kỹ thuật
    tech_patterns = [r'\(tech\)', r'kỹ thuật', r'chuyên ngành']
    tech_mask = pd.Series([False] * len(df))
    for p in tech_patterns:
        tech_mask |= df[col_target].str.contains(p, case=False, na=False)
    
    # 2. Từ viết tắt
    abbr_patterns = [r'\(vt', r'viết tắt', r'abbreviation']
    abbr_mask = pd.Series([False] * len(df))
    for p in abbr_patterns:
        abbr_mask |= df[col_target].str.contains(p, case=False, na=False)
        
    n_tech = tech_mask.sum()
    n_abbr = abbr_mask.sum()
    
    print(f"✅ Số lượng thuật ngữ kỹ thuật: {n_tech:,}")
    print(f"✅ Số lượng từ viết tắt/cụm từ viết tắt: {n_abbr:,}")
    
    if n_tech > 0:
        print("\n🔍 Ví dụ thuật ngữ kỹ thuật:")
        print(df[tech_mask][['english', col_target]].head(3).to_string(index=False))

def analyze_lengths(df):
    """Phân tích độ dài từ"""
    print("\n" + "="*60)
    print("📏 PHÂN TÍCH ĐỘ DÀI")
    print("="*60)
    
    # Tạo copy để tránh warning
    df_len = df.copy()
    
    df_len['len_en'] = df_len['english'].str.len()
    df_len['len_vi'] = df_len['vietnamese_analytics'].str.len()
    
    print(f"🇬🇧 Độ dài trung bình (English): {df_len['len_en'].mean():.2f} ký tự")
    print(f"🇻🇳 Độ dài trung bình (Vietnamese): {df_len['len_vi'].mean():.2f} ký tự")
    print(f"⬇️ Từ ngắn nhất EN: {df_len['len_en'].min()}")
    print(f"⬆️ Từ dài nhất EN: {df_len['len_en'].max()}")
    
    # Vẽ histogram
    plt.figure(figsize=(10, 5))
    sns.histplot(df_len['len_en'], bins=50, kde=True, color='teal', label='English Word Length')
    plt.title('Phân bố độ dài từ tiếng Anh', fontsize=12)
    plt.xlabel('Số ký tự')
    plt.ylabel('Số lượng từ')
    plt.legend()
    plt.savefig('word_length_dist.png', dpi=300)
    print("💾 Đã lưu biểu đồ: word_length_dist.png")

def main():
    # Cấu hình đường dẫn file input
    # Bạn có thể thay đổi đường dẫn này trỏ tới file bin.csv hoặc cleaned_dataset.csv
    input_file = "bin.csv" 
    
    # Load data
    df = load_robust_data(input_file)
    
    if df is not None and not df.empty:
        # Chạy các phân tích
        analyze_word_types(df)
        analyze_special_terms(df)
        analyze_lengths(df)
        
        print("\n" + "="*60)
        print("✅ HOÀN TẤT PHÂN TÍCH")
        print("="*60)
    else:
        print("Không có dữ liệu để phân tích.")

if __name__ == "__main__":
    main()
