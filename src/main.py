#!/usr/bin/env python3
"""
Road Segmentation (傳統影像處理實作)
模組化步驟：載入 -> 縮放/去噪 -> 色彩閾值 -> 邊緣偵測 -> ROI -> Hough 線偵測輔助 -> 形態學 -> 最大連通區域 -> 最終分割與可視化

每個步驟都會將結果影像儲存到專案的 `output/` 資料夾，檔名會標示步驟與來源檔名。
嚴格禁止使用任何深度學習或機器學習方法，本檔使用純 OpenCV 與 NumPy 的傳統方法。
"""

import os
import cv2
import numpy as np
import argparse
import glob

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')


def ensure_output_dir():
    # 確保 output 目錄存在，回傳絕對路徑供儲存使用
    out = os.path.abspath(OUTPUT_DIR)
    os.makedirs(out, exist_ok=True)
    return out


def save_step(img, src_name, step_name):
    """將中間影像儲存到 output/，檔名格式為 {step_name}_{src_basename}.png"""
    out_dir = ensure_output_dir()
    base = os.path.splitext(os.path.basename(src_name))[0]
    save_path = os.path.join(out_dir, f"{step_name}_{base}.png")
    # 注意：若 img 為單通道（灰階或二值），cv2.imwrite 會正確儲存為灰階 PNG
    # 如需保留 alpha 或特定格式可在此擴充。
    cv2.imwrite(save_path, img)
    return save_path


def load_image(path, width=None):
    # 以 OpenCV 讀取 BGR 影像；若讀取失敗則拋出錯誤
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"無法讀取影像: {path}")
    if width is not None:
        h, w = img.shape[:2]
        scale = width / float(w)
        img = cv2.resize(img, (width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def preprocess(img, blur_ksize=5):
    # 轉為灰階並做高斯模糊以降低雜訊，這有助於 Canny 邊緣偵測的穩定性
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # GaussianBlur 的 kernel 為奇數，大小與影像解析度相關；預設 5x5 為一般值
    gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    return gray


def color_mask_gray(img):
    """
    使用 HLS/HSV 的簡單色彩閾值來找尋『路面』區域（通常為灰色、低飽和度）

    原理與參數考量：
    - 使用 HLS 的飽和度（S）與亮度（L）來偵測灰色/暗色路面。
    - 路面通常飽和度較低（接近灰色），因此可用 S 上限來過濾彩色物體。
    - L（亮度）範圍可排除過暗或過亮的區域（例如強光反射或陰影）。
    """
    # 使用 HLS 色彩空間：H-色相, L-亮度, S-飽和度
    # 目的：以低飽和度 (S) 與適中亮度 (L) 找出灰色或暗色路面
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    H, L, S = cv2.split(hls)

    # 以下閾值為經驗值：S <= 50 表示低飽和；L 在 [40, 255] 排除極暗區
    # 注意：在不同光照下需調整，或使用自適應策略
    s_thresh = 50
    l_low, l_high = 40, 255

    mask = cv2.inRange(hls, (0, l_low, 0), (179, l_high, s_thresh))
    # 小範圍形態學開/閉以過濾雜點
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def edge_detection(gray, low=50, high=150):
    # Canny 邊緣偵測
    # 參數選擇：low/high 取決於影像對比，50/150 為常見起始值，可根據資料微調
    # low 為弱邊緣閾值，high 為強邊緣閾值；一般建議 high = low * 2~3
    edges = cv2.Canny(gray, low, high)
    return edges


def region_of_interest(img):
    # 建立一個多邊形 ROI，只保留影像下半部與中央區域
    h, w = img.shape[:2]
    mask = np.zeros_like(img)

    # ROI 設計為梯形：底部接近整個寬度，頂部往中間收窄
    # 參數 (0.10,0.40,0.60,0.95) 為經驗值，可依攝影機安裝高度/視角調整
    polygon = np.array([[
        (int(0.10 * w), h),               # 左下角稍微內縮
        (int(0.40 * w), int(0.60 * h)),   # 頂部收窄
        (int(0.60 * w), int(0.60 * h)),   # 頂部收窄
        (int(0.95 * w), h)                # 右下角稍微內縮
    ]], dtype=np.int32)

    if len(img.shape) > 2:
        cv2.fillPoly(mask, polygon, (255,) * img.shape[2])
    else:
        cv2.fillPoly(mask, polygon, 255)

    masked = cv2.bitwise_and(img, mask)
    return masked


def hough_line_mask(edges, src_shape,
                    rho=1, theta=np.pi/180, threshold=50,
                    min_line_len=80, max_line_gap=30):
    """
    使用 Probabilistic Hough Line Transform 偵測線段，並回傳以線段繪製的遮罩。

    參數說明：
    - rho, theta: 霍夫空間解析度，1 pixel 與 1 度通常夠用。
    - threshold: 累積閾值，數值愈高要求更多點共線才會被偵測出線。
    - min_line_len: 最小線段長度，避免偵測到短雜訊線段。
    - max_line_gap: 線段間允許的斷裂距離，若斷裂小於此會被連接為一條線。
    
    目的是找出可能的車道邊界，作為輔助資訊用於建立更穩定的路面區域。
    """
    # 使用 Probabilistic Hough Transform 偵測線段
    lines = cv2.HoughLinesP(edges, rho, theta, threshold, minLineLength=min_line_len, maxLineGap=max_line_gap)
    mask = np.zeros(src_shape[:2], dtype=np.uint8)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=6)
    # 膨脹使線段遮罩更寬，作為邊界提示
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def postprocess_and_extract_road(candidate_mask, hough_mask):
    # 合併色彩候選遮罩與 Hough 線段遮罩
    combined = candidate_mask.copy()

    if hough_mask is not None:
        combined = cv2.bitwise_or(combined, hough_mask)

    # 1. 使用適中的橢圓形 Kernel (35, 35) 做閉運算，填補路面破洞並連通車道
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    # 找輪廓並過濾雜訊
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_mask = np.zeros_like(closed)
    
    if contours:
        # 2. 直接抓取面積最大的輪廓 (確保抓到主車道)
        largest = max(contours, key=cv2.contourArea)
        
        # 3. 填滿真實輪廓 (不使用 Convex Hull，保留自然彎曲)
        cv2.drawContours(h_mask, [largest], -1, 255, thickness=-1)
        
        # 4. 邊緣柔化魔法：強烈高斯模糊後重新二值化
        h_mask = cv2.GaussianBlur(h_mask, (51, 51), 0)
        _, h_mask = cv2.threshold(h_mask, 127, 255, cv2.THRESH_BINARY)

    # 回傳最終二值遮罩（單通道），呼叫端會將其寫出並以 overlay 顯示
    return h_mask


def overlay_mask_on_image(img, mask, color=(0, 255, 0), alpha=0.5):
    # 將二值遮罩以半透明方式覆蓋在原圖上，方便視覺化
    overlay = img.copy()
    colored = np.zeros_like(img)
    colored[mask > 0] = color
    cv2.addWeighted(colored, alpha, overlay, 1 - alpha, 0, overlay)
    return overlay


def process_and_save(path, width=None):
    img = load_image(path, width=width)
    base = os.path.basename(path)

    # 1. 預處理（灰階 + 去噪）
    gray = preprocess(img)
    save_step(gray, base, '01_gray')

    # 2. 色彩閾值（找道路候選）
    color_mask = color_mask_gray(img)
    save_step(color_mask, base, '02_color_mask')

    # 3. 邊緣偵測
    edges = edge_detection(gray)
    save_step(edges, base, '03_edges')

    # 4. ROI（只保留前方區域）
    edges_roi = region_of_interest(edges)
    save_step(edges_roi, base, '04_edges_roi')
    color_roi = region_of_interest(color_mask)
    save_step(color_roi, base, '05_color_roi')

    # 5. Hough 線偵測輔助
    hough_mask = hough_line_mask(edges_roi, img.shape)
    save_step(hough_mask, base, '06_hough_mask')

    # 6. 結合與後處理
    final_mask = postprocess_and_extract_road(color_roi, hough_mask)
    save_step(final_mask, base, '07_final_mask')

    # 7. 覆蓋顯示
    overlay = overlay_mask_on_image(img, final_mask)
    save_step(overlay, base, '08_overlay')

    print(f"處理完成：{path} -> 輸出於 {ensure_output_dir()} (步驟影像已儲存)")


def process_folder(folder, width=960):
    # 處理資料夾中支援的影像檔案
    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    if not files:
        print(f"未在 {folder} 找到影像。請放置影像於資料夾或傳入單一檔案路徑。")
        return
    for f in files:
        try:
            process_and_save(f, width=width)
        except Exception as e:
            print(f"處理 {f} 時發生錯誤: {e}")


def main():
    parser = argparse.ArgumentParser(description='Road Segmentation (傳統影像處理)')
    parser.add_argument('--input', '-i', required=False, help='輸入影像或資料夾路徑（預設為 data/）')
    parser.add_argument('--width', type=int, default=960, help='調整輸入影像寬度以統一處理解析度')
    args = parser.parse_args()
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    default_data = os.path.join(base_dir, 'data')

    # 解析輸入路徑：若使用者提供相對路徑，嘗試以專案 base_dir 為基準進行解析
    if args.input:
        input_arg = args.input
        resolved = None
        # 若為絕對路徑且存在，直接使用
        if os.path.isabs(input_arg) and os.path.exists(input_arg):
            resolved = input_arg
        else:
            # 優先檢查直接相對路徑（相對於當前工作目錄）
            if os.path.exists(input_arg):
                resolved = os.path.abspath(input_arg)
            else:
                # 再嘗試相對於專案 base_dir
                candidate = os.path.join(base_dir, input_arg)
                if os.path.exists(candidate):
                    resolved = os.path.abspath(candidate)
                else:
                    # 最後嘗試把 input_arg 當作檔名放在 data/ 下
                    candidate2 = os.path.join(default_data, input_arg)
                    if os.path.exists(candidate2):
                        resolved = os.path.abspath(candidate2)

        if resolved is None:
            print(f"警告：找不到輸入路徑 '{args.input}'，將改為使用預設資料夾：{default_data}")
            resolved = default_data

        print(f"解析後的輸入路徑：{resolved}")
        if os.path.isdir(resolved):
            process_folder(resolved, width=args.width)
        else:
            process_and_save(resolved, width=args.width)
    else:
        # 若未指定，處理專案內的 data 資料夾
        print(f"未提供 --input，使用預設資料夾：{default_data}")
        process_folder(default_data, width=args.width)


if __name__ == '__main__':
    main()
