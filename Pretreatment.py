# 导入模块
from scipy.signal import medfilt
from scipy.io import wavfile
import numpy as np
import librosa
import os


# 定义音频预处理器，对样本语音进行预处理操作，包括：去噪、预加重。
class AudioPreprocessor:
    # 定义构造函数，用于初始化对象。
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate

    # 第一步：去噪。使用谱减法去噪。
    def spectral_subtraction_animal(self, signal, noise_reduce_factor=0.1, nfft_ms=32, hop_size_ms=16,
                                    animal_voice_band=(500, 10000)):
        """
        改进的谱减法去噪，保留动物声音
        :param signal: 原始信号
        :param noise_reduce_factor: 基础噪声抑制因子
        :param nfft_ms: FFT点数对应的时间窗口长度（毫秒）
        :param hop_size_ms: 帧移对应的时间步长（毫秒）
        :param animal_voice_band: 动物声音的预期频带范围(Hz)
        :return: 去噪后的信号
        """
        # 计算FFT和帧移参数。
        nfft = int(nfft_ms / 1000 * self.sample_rate)
        hop_size = int(hop_size_ms / 1000 * self.sample_rate)
        freqs = np.fft.rfftfreq(nfft, 1 / self.sample_rate)
        # 创建频带掩码：增强动物声音频带，抑制其他频带。
        band_mask = np.zeros(nfft // 2 + 1)
        lower_idx = np.argmax(freqs > animal_voice_band[0])
        upper_idx = np.argmax(freqs > animal_voice_band[1])
        band_mask[lower_idx:upper_idx] = 1.0  # 动物声音频带
        band_mask[:lower_idx] = 0.3  # 低频（可能包含人类语音）
        band_mask[upper_idx:] = 0.7  # 高频（可能包含环境噪声）

        # 改进的STFT计算（使用汉宁窗减少频谱泄漏）
        def stft(signal):
            window = np.hanning(nfft)
            num_frames = (len(signal) - nfft) // hop_size + 1
            stft_matrix = np.zeros((nfft // 2 + 1, num_frames), dtype=complex)
            for i in range(num_frames):
                frame = signal[i * hop_size: i * hop_size + nfft]
                frame = frame * window
                stft_matrix[:, i] = np.fft.rfft(frame, nfft)
            return stft_matrix

        # 改进的ISTFT计算
        def istft(stft_matrix):
            window = np.hanning(nfft)
            num_frames = stft_matrix.shape[1]
            signal_length = (num_frames - 1) * hop_size + nfft
            signal = np.zeros(signal_length)
            weight = np.zeros(signal_length)

            for i in range(num_frames):
                frame = np.fft.irfft(stft_matrix[:, i], nfft)
                frame = frame * window
                start = i * hop_size
                end = start + nfft
                signal[start:end] += frame
                weight[start:end] += window ** 2

            # 避免除以零
            weight[weight == 0] = 1e-10
            return signal / weight

        # 计算STFT和ISTFT
        stft_matrix = stft(signal)
        magnitude = np.abs(stft_matrix)
        phase = np.angle(stft_matrix)
        # 第一阶段：基于中值滤波的初始噪声估计
        noise_estimate = medfilt(magnitude, kernel_size=(1, 21))  # 横向中值滤波
        # 第二阶段：自适应噪声抑制。计算信噪比并调整抑制因子。
        snr = magnitude / (noise_estimate + 1e-10)
        adaptive_factor = noise_reduce_factor * (1 + np.exp(-0.5 * (snr - 1)))
        # 应用频带增强的谱减法
        clean_magnitude = magnitude - adaptive_factor * noise_estimate
        clean_magnitude = np.maximum(clean_magnitude, 0) * band_mask[:, np.newaxis]
        # 重建信号
        clean_stft = clean_magnitude * np.exp(1j * phase)
        denoised_signal = istft(clean_stft)
        denoised_signal = denoised_signal[:len(signal)]  # 后处理：限制动态范围，避免人工噪声
        return denoised_signal.real  # 返回去噪后的音频信号

    # 第二步：预加重。作用：将语音信号通过一个高通滤波器，提升高频部分，使得信号的频谱平坦。
    def pre_emphasis(self, denoised_signal, pre_emphasis=0.97):
        """
        :param denoised_signal: 去噪后的信号
        :param pre_emphasis: 预加重系数，介于0.9~1之间。通常设定为0.97.用于控制当前样本与前一个样本之间的差异，增强信号中的高频变化。
        :return: 预加重后的信号
        """
        # 定义预加重的公式：y[n]=x[n]-μx[n-1]，其中y[n]表示预加重后的信号，x[n]是原始信号，μ是预加重信号。
        emphasized_signal = np.append(denoised_signal[0], denoised_signal[1:] - pre_emphasis * denoised_signal[:-1])
        return emphasized_signal  # 返回预加重后的信号

    # 进行上述的预处理操作，并返回处理之后的信号。
    def preconditioning(self, original_signal):
        denoised_signal = self.spectral_subtraction_animal(original_signal)  # 去噪
        emphasized_signal = self.pre_emphasis(denoised_signal)  # 预加重
        return emphasized_signal  # 返回预处理后的信号


def save_5sec_clips(processed_signal, output_dir, sample_rate, original_file_name):
    """
    将预处理后的信号分割为5秒的片段，不足部分填充，并保存到指定目录.
    参数:
    :param processed_signal: 预处理后的音频信号
    :param output_dir: 输出目录路径
    :param sample_rate: 采样率(Hz)
    :param original_file_name: 原始文件名
    """
    os.makedirs(output_dir, exist_ok=True)  # 确保输出目录存在
    # 计算5秒对应的样本数
    clip_length = 5 * sample_rate
    signal_length = len(processed_signal)
    num_clips = signal_length // clip_length
    # 处理完整的5秒片段
    for i in range(num_clips):
        start = i * clip_length
        end = start + clip_length
        clip = processed_signal[start:end]
        # 保存片段
        file_name = f"{original_file_name}_{5 * (i + 1)}.wav"
        output_path = os.path.join(output_dir, file_name)
        wavfile.write(output_path, sample_rate, clip.astype(np.int16))
    # 处理剩余部分（不足5秒的部分）
    remainder = signal_length % clip_length
    if remainder > 0:
        start = num_clips * clip_length
        end = start + remainder
        clip = processed_signal[start:end]
        # 填充到5秒
        padded_clip = np.zeros(clip_length)
        padded_clip[:len(clip)] = clip
        # 保存填充后的片段
        file_name = f"{original_file_name}_{5 * (num_clips + 1)}.wav"
        output_path = os.path.join(output_dir, file_name)
        wavfile.write(output_path, sample_rate, padded_clip.astype(np.int16))


if __name__ == "__main__":
    input_dir = r"D:\Kaggle\birdclef_2025\train_audio"
    output_root_dir = "shortVideo"
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            input_file = os.path.join(root, file)
            try:
                audio_data, sample_rate = librosa.load(input_file, sr=None, mono=True)  # 使用librosa加载音频文件
                audio_data = audio_data / np.max(np.abs(audio_data)) * 32767  # 规范化音频数据到[-32767, 32767]范围
                preprocessor = AudioPreprocessor(sample_rate=sample_rate)  # 初始化预处理器
                processed_audio = preprocessor.preconditioning(audio_data)  # 预处理音频
                processed_audio = processed_audio / np.max(np.abs(processed_audio)) * 32767  # 规范化处理后的音频数据
                relative_path = os.path.relpath(root, input_dir)
                output_sub_dir = os.path.join(output_root_dir, relative_path)
                save_5sec_clips(processed_audio, output_sub_dir, sample_rate, file.split('.')[0])
                print(f"预处理完成，{input_file} 已保存到 {output_sub_dir} 目录")
            except Exception as e:
                print(f"处理音频文件 {input_file} 时出错: {e}")
