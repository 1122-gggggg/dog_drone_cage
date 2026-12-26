# dog_drone_cage

養殖箱網的空拍機＋機器狗（Unitree Go2）定位、水花偵測與白色箱網分割：用空拍影片建地圖，定位兩台相機，分割白色箱網、偵測
兩支影片的水花，對最靠近機器狗的兩口箱網估計投餵機率，在網頁上按時間同步播放。

- 相機位姿（建圖）：[DMap](https://github.com/cvg/dmap)（[arXiv 2612.35478](https://arxiv.org/abs/2612.35478)，VGGT-Omega）。
- 關鍵影格、EDM 三角化、稠密點雲、定位：[wulai-sfm-localization](https://github.com/1122-gggggg/wulai-sfm-localization)（submodule，固定版本）。
- 水花偵測：`splash/`（RF-DETR 分割箱網與水花）。
- 白色箱網分割：`cage_seg/`（YOLO26s-seg，類別 `white_box`）。

場域位置（澎湖）：約北緯 23.619°、東經 119.523°（取自空拍影片的 GPS，誤差數公尺以上）。

## 線上看

不用下載任何東西：**https://huggingface.co/spaces/hungchinlun/dog-drone-cage**
（全螢幕版 https://hungchinlun-dog-drone-cage.static.hf.space/index.html）。第一次要載入約 300 MB。

更新線上版：`HF_TOKEN=… python3 deploy_hf.py hungchinlun/dog-drone-cage`（需要 `huggingface_hub` 和已建好的 `stream_viewer/`；
是公開的靜態 Space，任何人都能看影片和下載檔案）。

## 檔案下載

程式在本 repo，大檔案放在 Google Drive，不用登入。大檔下載時 Google 提示「無法掃描病毒」，按「仍要下載」。

| 要做什麼 | 下載 | 大小 |
|---|---|---|
| 只看結果 | [定位檔案資料夾](https://drive.google.com/drive/folders/1Kilru1x8vpby-p2cWnA3VuMA3jl-o7mw) 的 `dog_drone_cage_viewer.zip` | 約 0.7 GB |
| 重跑流程 | 同一資料夾的 `dog_drone_cage_files.zip`（已含原始影片與權重） | 約 2.4 GB |
| 只要空拍原始影片 | [`P2560256.MP4`](https://drive.google.com/file/d/1DdjP-kJwBisjhYsGofdCvvq_IGUHJbw9/view) | 約 0.8 GB |
| 只要機器狗原始影片 | [`機器狗同時.mp4`](https://drive.google.com/file/d/1GR6XqQsTiPOCd3IWwSB8TDnvuADHnSly/view) | 約 0.15 GB |
| 只要空拍箱網分割權重 | [箱網分割模型資料夾](https://drive.google.com/drive/folders/1rR6hs-r3FUCehZDCvWAZQERiW0pSrJsp) 的 `whitebox-seg.pt`（`yolo26s-seg.pt` 本專案不用） | 約 23 MB |

## 只看結果（不用 GPU、不用重新推論）

1. 下載 `dog_drone_cage_viewer.zip`（見上表）。
2. 解壓整個 zip，進入 `dog_drone_cage_viewer/`：
   - Windows：雙擊 `start_windows.bat`
   - Linux／macOS：`bash start_linux_mac.sh`
3. 瀏覽器會自動打開 http://127.0.0.1:8020/。8020 被占用時改用 `python stream_viewer.py --port 8030`。

只需要 Python 3.8 以上和支援 WebGL 2 的瀏覽器（Chrome、Edge、Firefox），不必安裝任何套件。

畫面分成左右兩半，中間分隔線可拖曳（雙擊回到各一半）：

只分析最靠近機器狗的兩口箱網，範圍是在俯視圖上手標的（`calib/pens.json`，只計算框內的水花；本資料：箱網1＝白色箱子
#6·#7、箱網2＝#11·#12）：

- 左邊：3D 地圖、兩台相機、兩口箱網的範圍、其中此刻看到的水花（空拍機紅色、機器狗紫色），以及四個白色箱子：
  空拍看到亮黃、機器狗看到亮青、兩台都看到亮綠。
- 右邊：兩支影片。畫面疊上兩口的水面範圍、範圍內的水花和白色箱子（標編號）；旁邊分口列出投餵機率、三個分項
  （強度、密度、塊數）和水花塊數，以及到目前為止的投餵機率曲線（點曲線可跳到該時刻）。某口超過一半不在畫面內時不給分。

右上方是**投料判斷**：空拍、機器狗各自對箱網1、箱網2 顯示「可投料」或「不可投料」，下方色條是到目前為止的區間。
規則在 `feeding.py`：水花覆蓋率低於 2% 持續 5 秒＝可投料，高於 5% 持續 2 秒＝不可投料。兩台的判斷可能不同：機器狗
逆光時反光會被算成水花（偏向不可投料），平視角度也可能低估遠處水花。門檻沒有用實際投料紀錄驗證過。

「水花」和「白色箱網」勾選框可分別關閉影片和地圖上的標示。

## 讓別的電腦打開（伺服器留在本機）

```bash
bash share.sh
```

需要 [`cloudflared`](https://github.com/cloudflare/cloudflared/releases)（免帳號）。腳本印出密碼，接著在記錄裡印出一個
`https://….trycloudflare.com` 網址；把網址和密碼給對方，任何電腦的瀏覽器都能看（帳號欄隨意填）。本機要開著，
按 Ctrl+C 停止分享。每次重新執行網址都會變；要固定密碼就先設 `VIEWER_PASSWORD`。影像裡有人員和場域，只分享給需要看的人。

## 重跑（需要 NVIDIA 顯示卡，Linux）

```bash
git clone --recurse-submodules https://github.com/1122-gggggg/dog_drone_cage
cd dog_drone_cage
bash wulai-sfm-localization/mapping/安裝.sh      # 安裝引擎（含 EDM）
PY=wulai-sfm-localization/mapping/third_party/envs/engine/bin/python
```

引擎的安裝腳本仍會裝 GlueMap（引擎啟動檢查需要），本專案不執行它。

地圖、定位檔、權重與原始影片打包成 `dog_drone_cage_files.zip`（見[檔案下載](#檔案下載)）。
**安裝完成後**才在 repo 根目錄解壓（先解壓會讓安裝程式把 EDM 裝錯位置）：

```bash
unzip -o dog_drone_cage_files.zip -d .
```

| zip 內路徑 | 內容 |
|---|---|
| `data/` | 空拍與機器狗的定位地圖、稠密點雲、逐幀定位結果、兩張地圖的對齊、水花與白色箱網結果 |
| `data/dog_labels/` | 機器狗視角的白色箱網標註（labelme，影像＋`.json`＋`negatives.txt`） |
| `videos/` | 空拍 `P2560256.MP4`、`機器狗同時.mp4` |
| `wulai-sfm-localization/…` | BoQ 與 EDM 權重 |
| `splash/model/checkpoint_best_total.pth` | 水花偵測權重 |
| `cage_seg/model/whitebox-seg.pt` | 白色箱網分割權重（空拍） |
| `cage_seg/model/whitebox-dog-seg.pt` | 白色箱網分割權重（機器狗視角微調） |

### 使用

```bash
$PY build_viewer.py                     # 由結果重建畫面資料（stream_viewer/）
$PY stream_viewer.py                    # http://127.0.0.1:8020/
$PY localize.py drone                   # 重新定位（依影片實際速度執行）
$PY localize.py dog
$PY align_dog.py                        # 重算機器狗地圖到空拍地圖的對齊
$PY sync_videos.py                      # 由狗畫面裡的空拍機重算兩支影片的時間差
```

### 水花偵測

水花模型用自己的 Python 環境（權重需要 rfdetr 1.3.0）：

```bash
python3.11 -m venv .venv-splash && .venv-splash/bin/pip install -r splash/requirements.txt
SP=.venv-splash/bin/python

# 兩支可以同時跑。只有空拍加去反光
$SP splash/splash_detect.py videos/P2560256.MP4 --filter-glare --out data/splash/drone &
$SP splash/splash_detect.py videos/機器狗同時.mp4 --out data/splash/dog & wait

$PY build_viewer.py                     # 分口計分（pens.py）並重建畫面資料
```

偵測輸出（整個畫面）：`frames.jsonl`（水花輪廓）、`flow_info.csv`、`flow_prob.csv`、`overlay.mp4`。分口結果在
`data/pens/<相機>/<箱號>/`：`flow_info.csv`（水花特徵）、`flow_prob.csv`（投餵機率）、`summary.json`
（投餵高峰、停止投餵、受驚時刻、趨勢斜率）與三張曲線圖，只含該口在畫面內的影格。分口計分的面積用一口 49 m²、
2500 尾、0.4（`splash/features.py` 的預設）。

### 標箱網範圍

```bash
$PY mark_pens.py pen_marks              # 俯視圖 pen_marks/topview.png，預先放上目前的兩個框
labelme pen_marks/topview.png --labels 箱網1,箱網2    # 調整或重畫兩個多邊形，自動存檔
$PY mark_pens.py pen_marks --apply      # 寫進 calib/pens.json
$PY build_viewer.py                     # 依新範圍重算
```

`calib/pens.json` 不存在時，改用每口兩個白色箱子推算的 6.4×7 m 矩形。框的座標是地圖的東北公尺，換地圖要重標。

### 搶食強度報告

```bash
$PY report.py --out report              # report.md、strength.png、feeding.png、strength_per_second.csv
```

箱網1、箱網2 的投料時機區間、逐秒的搶食強度（投餵機率）、整段與每分鐘統計、兩台相機的差異。

### 白色箱網分割

和水花偵測用同一個 Python 環境。空拍和機器狗各用一個模型：

```bash
$SP cage_seg/segment.py videos/P2560256.MP4 --out data/boxes/drone
$SP cage_seg/segment.py videos/機器狗同時.mp4 --weights cage_seg/model/whitebox-dog-seg.pt --out data/boxes/dog
$PY build_viewer.py
```

預設只留信心值 0.5 以上的偵測（`--conf`）。

機器狗模型是用 labelme 標註狗視角影格、從空拍模型微調的。重訓：

```bash
$SP cage_seg/finetune.py data/dog_labels --out runs/whitebox-dog   # 新模型在 runs/whitebox-dog/model.pt
```

標註資料夾放影像和 labelme 的 `.json`（標籤 `white_box`）。沒有 `.json` 的影像不使用；確定畫面裡沒有白色箱網的，
檔名（不含副檔名）寫進資料夾裡的 `negatives.txt`。`--holdout <檔名…>` 保留指定影像只做評分。

### 從影片建地圖

DMap 要裝在另一個 Python 環境（Python 3.12 以上、PyTorch 2.13 以上）。先在 Hugging Face 同意
[facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) 的條款（非商業授權）並登入：

```bash
git clone https://github.com/cvg/dmap ../dmap && git -C ../dmap checkout 0892180
python3.12 -m venv .venv-dmap && . .venv-dmap/bin/activate
(cd ../dmap && pip install ./dsolve ".[match,pipeline]" \
  && pip install --no-deps "git+https://github.com/facebookresearch/vggt-omega@39a0cb8af88554f15ddcb5354cd52bde588fa014")
for w in vggt_omega_1b_512 dmap_vggt_omega romaomega; do python -m dmap.matcher.weights fetch $w --dest ../dmap/weights; done
deactivate

D="--dmap .venv-dmap/bin/dmap --weights ../dmap/weights"
$PY build_map.py drone $D      # data/out/cage（含稠密點雲）
$PY build_map.py dog $D        # data/out_dog/dog
```

`build_map.py` 依序做：引擎抽關鍵影格 → DMap 用固定內參解位姿 → 引擎做 EDM 重三角化、MegaLoc 與稠密化。
要放到新的資料夾時設定 `CAGE_DATA`；`data/` 裡已有完成的地圖時不會重建。
地圖單位是任意的，而定位器的 `max_jump_u` 以地圖單位計；加 `--like <舊地圖的 COLMAP model>`
可讓新地圖和舊地圖同樣大小。

`localize.py` 在 `data/site_export/` 不存在時才匯出場域；重建地圖後要先把舊的 `data/site_export/` 和
`wulai-sfm-localization/地圖檔/場域/cage_*` 移走。

## 做法與限制

- 機器狗在甲板高度，和高空視角差太多，不能直接用空拍地圖定位：先用狗自己的影片建圖定位，
  再用兩邊都看得到的浮筒算出兩張地圖的相似變換（浮筒重投影誤差中位數約 10 px）。
  重建後若要重新點選浮筒，改 `align_dog.py` 裡的像素座標（目前對應這兩支影片）。
- 空拍機是用建圖用的同一支影片定位，成功率不代表精度；機器狗位置沒有外部量測可比對。
- **投餵機率未針對這個場域校正。** 模型的機率分布來自另一組固定視角的訓練資料；這裡是移動中的空拍機與甲板視角。
  分口計分用手標的箱網範圍當面積基準（每口約 30 m²），仍假設畫面裡的像素面積均勻，平視的狗畫面偏差較大。
  曲線只適合看相對變化，不能當投餵量；兩台相機的分數不保證一致。
- **去反光**（`--filter-glare`：把密集的近白色亮點及周圍 34 px 從水花遮罩扣掉）的門檻是針對空拍畫面、640×360 調的。
  仍可能留下零星反光，緊鄰亮點的真水花也可能被一起扣掉。機器狗畫面不套用：逆光下投餵水花本身就接近純白，會被當成
  反光扣掉一大塊。所以**機器狗的水花與投餵機率含反光**，水花模型也會把甲板上人員的淺色長褲、黑色浮筒上的亮點當成水花。
- 機器狗的白色箱網模型只用 35 張影格訓練（20 張有標註、15 張沒有箱網），全部來自同一支影片：保留 4 張不訓練時
  mask mAP50 0.97（原模型 0），但換場景、換天氣的表現沒有測過。
- 地圖上的箱網位置取自空拍偵測（和點雲裡的白色箱體相差中位數 0.26 m）。機器狗的偵測框不投到地圖上（平視投影
  誤差大），而是把地圖箱網投進狗畫面認出是幾號；空拍約 96%、機器狗約 97% 的偵測框能對到地圖箱網。同一組對應也用來
  修正相機角度，再把箱網範圍投進畫面。
- 地圖上的水花是把影片裡的輪廓從相機位姿投到水面（`build_viewer.py` 的 `WATER_Z`），不是實際量測。
  兩台相機同看一口箱網時，投影位置的差距中位數約 1 m；離相機越遠、視角越平越不準，超過 25 m 的不標。
- `splash/splash_detect.py` 預設從第 0 幀開始偵測（`--start-frame` 可略過前段）。
- `calib/`：兩台相機內參；`go2_camera.json` 另含相機到機身的外參（Unitree URDF）。
- 路徑可用環境變數覆蓋：`CAGE_DATA`、`CAGE_VIDEOS`、`CAGE_WULAI`、`CAGE_EDM`。
