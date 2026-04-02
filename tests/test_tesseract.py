"""测试 Tesseract 配置"""
import os
import sys
import subprocess

# 配置环境变量 - 尝试设置到 tessdata 目录本身
tesseract_root = r'D:\Program Files\Tesseract-OCR'
tessdata_dir = os.path.join(tesseract_root, 'tessdata')

# 方法1: 设置为 tessdata 目录
os.environ['TESSDATA_PREFIX'] = tessdata_dir + os.sep
os.environ['PATH'] = tesseract_root + os.pathsep + os.environ.get('PATH', '')

print(f"TESSDATA_PREFIX: {os.environ['TESSDATA_PREFIX']}")
print(f"tessdata 目录: {tessdata_dir}")
print(f"tessdata 存在: {os.path.exists(tessdata_dir)}")

# 列出语言包
if os.path.exists(tessdata_dir):
    files = [f for f in os.listdir(tessdata_dir) if f.endswith('.traineddata')]
    print(f"语言包: {files}")

# 直接用命令行测试
print("\n直接测试 tesseract 命令:")
result = subprocess.run(
    [os.path.join(tesseract_root, 'tesseract.exe'), '--list-langs'],
    capture_output=True,
    text=True,
    env=os.environ
)
print("STDOUT:", result.stdout)
print("STDERR:", result.stderr)

try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = os.path.join(tesseract_root, 'tesseract.exe')

    print('\nTesseract path:', pytesseract.pytesseract.tesseract_cmd)
    print('Version:', pytesseract.get_tesseract_version())

    # 测试简单 OCR
    from PIL import Image
    from PIL import ImageDraw

    # 创建测试图像
    img = Image.new('RGB', (100, 30), color='white')
    draw = ImageDraw.Draw(img)
    draw.text((10, 5), "Test", fill='black')

    # OCR 测试
    text = pytesseract.image_to_string(img, lang='eng')
    print('OCR result:', text.strip())

    print('\n✓ Tesseract 配置成功!')

except Exception as e:
    print(f'\n✗ 错误: {e}')
    import traceback
    traceback.print_exc()