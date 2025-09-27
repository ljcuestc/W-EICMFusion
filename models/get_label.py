import os

def write_filenames_to_txt(folder_path: str, output_txt_path: str) -> None:
    try:
        # 获取文件夹中的所有文件名
        filenames = os.listdir(folder_path)
        
        # 按行将文件名写入到txt文件
        with open(output_txt_path, 'w') as txt_file:
            for filename in filenames:
                # 确保只写入文件，不包括子目录
                if os.path.isfile(os.path.join(folder_path, filename)):
                    txt_file.write(filename + '\n')
        print(f"文件名已写入到 {output_txt_path}")
    except Exception as e:
        print(f"发生错误: {e}")

# 示例使用
write_filenames_to_txt('/home/wxc/xuexi/vis_ir_Fusion/Mamba/Mymamba/CMfuse/data/testdata/MSRS/ir', 'label.txt')