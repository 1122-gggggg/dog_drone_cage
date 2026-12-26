# dog_drone_cage

澎湖養殖箱網：用空拍機和機器狗（Unitree Go2）的影片建 3D 地圖、定位兩台相機、偵測水花，判斷兩口箱網能不能投料。

## 看結果

- **線上**：https://huggingface.co/spaces/hungchinlun/dog-drone-cage
  （全螢幕版 https://hungchinlun-dog-drone-cage.static.hf.space/index.html ）
- **本機**：到 [Google Drive](https://drive.google.com/drive/folders/1Kilru1x8vpby-p2cWnA3VuMA3jl-o7mw) 下載
  `dog_drone_cage_viewer.zip`（不用登入），解壓後 Windows 雙擊 `start_windows.bat`，Linux／macOS 執行
  `bash start_linux_mac.sh`。只需要 Python 3.8+ 和 Chrome／Edge／Firefox。

## 畫面

- 左：3D 地圖、兩台相機、箱網1 和箱網2 的範圍、水花（空拍紅、狗紫）、白色箱子。
- 右上：**投料判斷**，空拍和狗各自對兩口顯示「可投料／不可投料」。水花覆蓋率 <2% 持續 5 秒＝可投料，
  >5% 持續 2 秒＝不可投料。
- 右下：兩支影片，以及每口的投餵機率（強度、密度、塊數）和曲線。

## 程式

| 檔案 | 做什麼 |
|---|---|
| `build_map.py` | 用空拍或狗的影片建地圖（[DMap](https://github.com/cvg/dmap)） |
| `localize.py` | 逐幀定位相機 |
| `align_dog.py` | 把狗的地圖對齊到空拍地圖 |
| `sync_videos.py` | 算兩支影片的時間差 |
| `splash/splash_detect.py` | 偵測水花 |
| `cage_seg/segment.py`、`finetune.py` | 分割白色箱子；用 labelme 標註微調 |
| `build_viewer.py` | 彙整成網頁資料（含 `pens.py` 分口計分、`feeding.py` 投料判斷） |
| `mark_pens.py` | 在俯視圖上標兩口箱網的範圍（存到 `calib/pens.json`） |
| `report.py` | 輸出投料時機與搶食強度報告（圖、CSV） |
| `stream_viewer.py`、`.html` | 網頁 |
| `share.sh`、`deploy_hf.py` | 對外分享（密碼通道）、部署到 Hugging Face |

## 重跑

需要 Linux、NVIDIA 顯示卡、ffmpeg。

### 安裝

```bash
git clone --recurse-submodules https://github.com/1122-gggggg/dog_drone_cage && cd dog_drone_cage
bash wulai-sfm-localization/mapping/安裝.sh
PY=wulai-sfm-localization/mapping/third_party/envs/engine/bin/python
python3.11 -m venv .venv-splash && .venv-splash/bin/pip install -r splash/requirements.txt
SP=.venv-splash/bin/python
```

安裝完**之後**，把同一個 Drive 資料夾的 `dog_drone_cage_files.zip`（影片、地圖、權重、結果、標註，約 2.4 GB）解壓到 repo 根目錄：
`unzip -o dog_drone_cage_files.zip -d .`

### 用現成結果重建網頁

```bash
$PY build_viewer.py
$PY stream_viewer.py          # http://127.0.0.1:8020/
$PY report.py --out report
```

### 從影片重新偵測

```bash
$SP splash/splash_detect.py videos/P2560256.MP4 --filter-glare --out data/splash/drone
$SP splash/splash_detect.py videos/機器狗同時.mp4 --out data/splash/dog
$SP cage_seg/segment.py videos/P2560256.MP4 --out data/boxes/drone
$SP cage_seg/segment.py videos/機器狗同時.mp4 --weights cage_seg/model/whitebox-dog-seg.pt --out data/boxes/dog
$PY build_viewer.py
```

### 重新定位

```bash
$PY localize.py drone
$PY localize.py dog
$PY align_dog.py              # 換影片要先改裡面手點的浮筒座標
$PY sync_videos.py
```

### 重新建地圖

DMap 要另一個環境（Python 3.12+、PyTorch 2.13+），並先在 Hugging Face 同意
[VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) 的非商業授權條款：

```bash
git clone https://github.com/cvg/dmap ../dmap && git -C ../dmap checkout 0892180
python3.12 -m venv .venv-dmap && . .venv-dmap/bin/activate
(cd ../dmap && pip install ./dsolve ".[match,pipeline]" \
  && pip install --no-deps "git+https://github.com/facebookresearch/vggt-omega@39a0cb8af88554f15ddcb5354cd52bde588fa014")
for w in vggt_omega_1b_512 dmap_vggt_omega romaomega; do python -m dmap.matcher.weights fetch $w --dest ../dmap/weights; done
deactivate
D="--dmap .venv-dmap/bin/dmap --weights ../dmap/weights"
$PY build_map.py drone $D && $PY build_map.py dog $D
```

`data/` 已有地圖時不會重建（用 `CAGE_DATA` 指定新資料夾）。重建後要先移走 `data/site_export/` 和
`wulai-sfm-localization/地圖檔/場域/cage_*` 再定位。

### 其他

```bash
# 重標箱網範圍（需要 labelme）
$PY mark_pens.py pen_marks && labelme pen_marks/topview.png --labels 箱網1,箱網2
$PY mark_pens.py pen_marks --apply && $PY build_viewer.py
# 微調機器狗的白色箱子模型
$SP cage_seg/finetune.py data/dog_labels --out runs/whitebox-dog
# 分享：本機當伺服器（需要 cloudflared），或部署到 Hugging Face（公開）
bash share.sh
HF_TOKEN=… python3 deploy_hf.py <帳號>/<名稱>
```

## 限制

- **投料判斷沒有用實際投料紀錄驗證過**，門檻是依這支影片訂的。
- 投餵機率模型沒有針對這個場域校正，只能看相對高低。
- 機器狗逆光時，反光會被算成水花（偏向不可投料）；空拍的去反光也可能扣掉部分真水花。
- 狗的白色箱子模型只用同一支影片的 35 張影格訓練，換場景未測。
- 地圖上的水花是從影片投到水面的估計位置；機器狗位置沒有外部量測可比對。
- 影片裡有人員和場域位置（約 23.619°N、119.523°E），分享前注意。
