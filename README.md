# 道路分割專案 (Road Segmentation)

## 專案目錄結構

```text
Road_Detection/
├── src/                 # 核心原始碼 (main.py 等)
├── data/                # 原始測試道路影像 (.jpg)
├── output/              # 各階段演算法輸出與對比結果
└── README.md            # 專案技術文件
```

## 專案說明

本專案採用純粹的傳統電腦視覺方法（不使用任何深度學習或機器學習模型），以 OpenCV 與 NumPy 為主體工具，實作像素級道路分割（road segmentation）。程式實作位於 [Road_Detection/src/main.py](Road_Detection/src/main.py)，會將每個處理階段的中間結果儲存於 `output/`，方便分析與報告製作。

## 實驗目標

- 在資源受限（嵌入式/邊緣）環境下，以傳統影像處理達成可用的道路分割結果。
- 提取路面候選區域（以 HLS 色彩與邊緣資訊為主）、偵測車道／路緣的幾何提示（Hough 線段），並以形態學與輪廓策略生成最終遮罩。
- 提供每階段輸出以便於結果對比與參數調校。

## 技術分析與實作細節

以下內容均直接對應程式 `src/main.py` 的實際實作與參數設定。

- 影像前處理（灰階化 + 高斯模糊）
  - 實作位置：`preprocess()`。
  - 原理：將 BGR 轉為灰階以簡化後續邊緣偵測；以 GaussianBlur (default 5x5) 去除高頻噪訊，避免 Canny 產生過多斷續邊緣。
  - 參數考量：blur kernel 大小與輸入解析度相關，高解析度可調大以增強去噪效果，但會抹除細節。

- 色彩特徵提取（HLS）
  - 實作位置：`color_mask_gray()`。
  - 原理：將影像轉為 HLS（Hue, Lightness, Saturation），路面（如柏油）常呈低飽和（低 S）且亮度處於中間範圍，因此使用 S 上限與 L 範圍做 inRange 二值化。
  - 程式參數：預設 S <= 50，L ∈ [40,255]（經驗值）。
  - 後處理：以 7x7 橢圓形 Kernel 做 morphology open & close 以濾除雜點。

- 邊緣偵測與 Hough 線段（輔助）
  - 實作位置：`edge_detection()`, `hough_line_mask()`。
  - 原理：Canny 提供強邊界資訊（low=50, high=150），HoughLinesP 聚合邊緣點為線段（rho=1, theta=1°），回傳線段後以厚線繪製並膨脹（dilate kernel 25x25）作為一個「軟邊界遮罩」，輔助色彩遮罩不足時提供幾何提示。
  - 參數：Hough threshold=50, minLineLen=80, maxLineGap=30 為目前實作中的經驗值，可依場景調整。

- 感興趣區域（ROI）設計
  - 實作位置：`region_of_interest()`。
  - 設計：以影像下半部梯形遮罩保留前方車道（頂部收窄為 0.40~0.60w、頂端高度為 0.6h），目的是排除天空、遠方地景及側邊干擾。

- 後處理與邊緣柔化生成
  - 實作位置：`postprocess_and_extract_road()`。
  - 流程（程式實作）：
    1. 將色彩遮罩與 Hough 遮罩以 bitwise_or 合併，保留幾何提示。
    2. 使用較寬扁的橢圓形 Kernel (35x35) 做 morphology close，填補路面破洞並連通車道。
    3. 找外部輪廓，直接提取面積最大的主車道輪廓，並將真實輪廓填滿。
    4. **邊緣柔化魔法**：對填滿的遮罩施加強烈的高斯模糊 (51x51)，再使用固定閾值 (127) 重新二值化。此操作能消除傳統像素處理帶來的鋸齒狀與死板折線，生成如真實道路般平滑且自然彎曲的邊緣。

  - 設計取捨：本實作以模糊+閾值的方式生成最終遮罩，優點為邊緣自然、較少鋸齒；可能缺點為在多物體貼近道路邊界時會有輕微包覆，需要搭配面積過濾與 ROI 限制以降低誤判。

- 視覺化
  - 實作位置：`overlay_mask_on_image()`。
  - 將最終單通道遮罩以半透明綠色覆蓋於原圖（alpha=0.5），產出便於人工檢視的 overlay 圖檔。

## 系統設計流程（Mermaid）

```mermaid
flowchart TD
  A[Input Image] --> B[Resize / Standardize]
  B --> C[Preprocess: Gray + Gaussian Blur]
  C --> D1[Canny Edge Detection]
  C --> D2[Color Mask (HLS: L & S Threshold)]
  D1 --> E[ROI Masking (梯形)]
  D2 --> E
  E --> F[Hough Line Detection (輔助遮罩)]
  F --> G[Combine Color Mask & Hough Mask]
  G --> H[Morphology: Close (kernel 35x35)]
  H --> I[Contour Extraction (select largest contour)]
  I --> J[Post-process: Fill -> Strong Gaussian Blur (51x51) -> Threshold(127)]
  J --> K[Final Binary Road Mask (Smoothed)]
  K --> L[Overlay on Original Image (Visualization)]
  L --> M[Save All Intermediate Results to output/]
```

## 實驗結果對比（表格模板）

|                       步驟名稱 | 處理原理說明                                                            | 影像成果（請放入 output/ 中對應檔案路徑）  |
| -----------------------------: | ----------------------------------------------------------------------- | ------------------------------------------ |
|              原始圖 (Original) | 原始 BGR 圖像，作為基準。                                               | ![](output/原始檔名.png)                   |
|         灰階去噪 (Gray + Blur) | `preprocess()`：灰階化 + GaussianBlur(5x5)。                            | ![](output/01_gray_<<basename>>.png)       |
|      色彩遮罩 (HLS Color Mask) | `color_mask_gray()`：HLS 篩選（S<=50, L∈[40,255]）再 morphology 開/閉。 | ![](output/02_color_mask_<<basename>>.png) |
|          ROI 篩選 (ROI Masked) | `region_of_interest()`：梯形遮罩保留前方車道區域。                      | ![](output/05_color_roi_<<basename>>.png)  |
|                 Hough 輔助遮罩 | `hough_line_mask()`：HoughLinesP 偵測線段並膨脹為遮罩。                 | ![](output/06_hough_mask_<<basename>>.png) |
| 最終遮罩（柔化後）(Final Mask) | `postprocess_and_extract_road()`：...                                   | ![](output/07_final_mask_<<basename>>.png) |
|       最終覆蓋視覺化 (Overlay) | `overlay_mask_on_image()`：半透明覆蓋於原圖。                           | ![](output/08_overlay_<<basename>>.png)    |

## 使用說明（快速上手）

- 建議環境：Conda Python，需安裝 `opencv-python` 與 `numpy`。
- 安裝範例：

```bash
conda create -n Road_Detection python=3.10 -y
conda activate Road_Detection
pip install opencv-python numpy
```

- 執行：

```bash
# 在專案根目錄下執行 (Road_Detection)
python src/main.py --input data
# 或指定單一影像
python src/main.py --input data/example1.jpg
```

## 系統限制（Limitations）

- 對光照變化敏感：HLS 閾值在強逆光或夜間會失效，建議加入亮度正規化（例如 CLAHE）。
- 反光/積水干擾：高亮反射區域會影響 L 通道判斷，造成誤分類。
- 標線缺失或磨損：Hough 依賴明顯線段，標線不明顯時輔助效果下降。

## 未來改進建議

- 可加入自適應閾值或環境感測（光照估計）在初始化階段自動調整 L/S 閾值。
- 若可接受少量學習方法，可混合統計色彩模型或輕量分類器改善極端場景的魯棒性（但會違反「完全不使用 ML/DL」的前提）。

---

檔案： [Road_Detection/src/main.py](Road_Detection/src/main.py)
輸出路徑： `Road_Detection/output/`
