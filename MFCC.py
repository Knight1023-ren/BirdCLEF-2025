# 导入模块
import librosa.display
from io import BytesIO
from PIL import Image
import matplotlib
import os

matplotlib.use('TkAgg')  # 设置为TkAgg
import matplotlib.pyplot as plt

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


def MFCC(data_dir, mfcc_dir, size=224):
    os.makedirs(mfcc_dir, exist_ok=True)  # 确保输出目录存在
    # 遍历音频文件夹并提取 MFCC 特征
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            # 对音频文件进行处理。
            file_path = os.path.join(root, file)
            label_folder = os.path.basename(root)
            try:
                original_signal, sample_rate = librosa.load(file_path, sr=None)  # 加载音频文件
                mfccs = librosa.feature.mfcc(y=original_signal, sr=sample_rate, n_mfcc=13)  # 提取 MFCC 特征
                mfcc_file_name = f"{label_folder}_{file.split('.')[0]}.png"  # 保存为 PNG 格式
                mfcc_file_path = os.path.join(mfcc_dir, mfcc_file_name)
                # 绘制 MFCC 系数热力图
                plt.figure(figsize=(12, 12))
                librosa.display.specshow(mfccs, sr=sample_rate, cmap='viridis')
                buf = BytesIO()
                plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)  # 保存图像，去除多余空白
                plt.close()  # 关闭图像，节省内存空间。
                buf.seek(0)
                img = Image.open(buf)
                img_resized = img.resize((size, size))
                img_resized.save(mfcc_file_path)
            except Exception as e:
                print(f"处理文件 {file_path} 时出错: {e}")  # 如果处理文件出错抛出错误信息。


# 定义训练集的路径以及对应MFCC特征图的存放路径。
data_dir_train = r"D:\PythonProject\pythonProject\Kaggle\BirdClef\shortVideo"  # 读取音频文件路径。
mfcc_dir_train = r"D:\PythonProject\pythonProject\Kaggle\BirdClef\MFCC_224"  # 用于存储音频文件相应的MFCC特征热力图像的路径。
MFCC(data_dir_train, mfcc_dir_train)  # 提取训练集的MFCC特征。
