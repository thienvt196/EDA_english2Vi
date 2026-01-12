import pandas as pd
def clean_dataset(input_file, output_file):
    data = []
    header = ['english', 'vietnamese_analytics'] # Mặc định nếu file không có header chuẩn



    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # Xử lý header từ dòng đầu tiên
        if len(lines) > 0:
            first_line = lines[0].strip().split(',', 1)
            if len(first_line) == 2:
                header = first_line
                lines = lines[1:] # Bỏ dòng đầu nếu là header
            
            # Duyệt qua từng dòng dữ liệu
            for line in lines:
                line = line.strip()
                if not line: continue 
                
                # Split chỉ tại dấu phẩy ĐẦU TIÊN
                parts = line.split(',', 1)
                
                if len(parts) == 2:
                    data.append(parts)
                elif len(parts) == 1:
                    # Giữ lại dòng thiếu (chỉ có cột 1) thay vì xóa
                    data.append([parts[0], ""])
                    
        # Tạo DataFrame
        df = pd.DataFrame(data, columns=header)
        
        # --- CÁC BƯỚC LÀM SẠCH ---
        
        # 1. Điền giá trị rỗng thay vì xóa (fillna)
        df = df.fillna("")
        
        # 2. Chuẩn hóa chuỗi (strip whitespace)
        for col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            
        # 3. Thống kê trước khi xóa trùng
        print(f"Tổng số dòng đọc được: {len(df)}")
        
        # 4. Xóa trùng lặp (chỉ khi trùng cả 2 cột)
        df_clean = df.drop_duplicates()
        print(f"Số dòng bị xóa do trùng lặp: {len(df) - len(df_clean)}")
        print(f"Số dòng còn lại: {len(df_clean)}")
        
        # 5. Lưu file
        df_clean.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"Đã lưu file sạch tại: {output_file}")
        
        return df_clean

    except Exception as e:
        print(f"Có lỗi xảy ra: {e}")
        return None

# Chạy hàm
if __name__ == "__main__":
    clean_dataset(r"E:\DATA\1_test_Src\src\python\english_rag\bin.csv", r"E:\DATA\1_test_Src\src\python\english_rag\update_v2\cleaned_dataset.csv")