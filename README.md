# dog_drone_cage

養殖箱網的空拍機＋機器狗（Unitree Go2）定位：用空拍影片建地圖，定位兩台相機，在網頁上按時間同步播放。
建圖與定位使用 [wulai-sfm-localization](https://github.com/1122-gggggg/wulai-sfm-localization)（submodule，固定版本）。

場域位置（澎湖）：約北緯 23.619°、東經 119.523°（取自空拍影片的 GPS，誤差數公尺以上）。

## 只看結果（不用 GPU、不用重新定位）

1. 到 [Google Drive 資料夾](https://drive.google.com/drive/folders/1Kilru1x8vpby-p2cWnA3VuMA3jl-o7mw)
   下載 `dog_drone_cage_viewer.zip`（約 790 MB，不用登入）。Google 提示「無法掃描病毒」時按「仍要下載」。
2. 解壓整個 zip，進入 `dog_drone_cage_viewer/`：
   - Windows：雙擊 `start_windows.bat`
   - Linux／macOS：`bash start_linux_mac.sh`
3. 瀏覽器會自動打開 http://127.0.0.1:8020/。8020 被占用時改用 `python stream_viewer.py --port 8030`。

只需要 Python 3.8 以上和支援 WebGL 2 的瀏覽器（Chrome、Edge、Firefox），不必安裝任何套件。
畫面是已經算好的定位結果。zip 裡另附完整稠密點雲 `點雲/drone_dense.ply`。

## 重跑建圖或定位（需要 NVIDIA 顯示卡）

```bash
git clone --recurse-submodules https://github.com/1122-gggggg/dog_drone_cage
cd dog_drone_cage
bash wulai-sfm-localization/mapping/安裝.sh      # 安裝引擎（含 EDM），之後的指令都用它的 Python
PY=wulai-sfm-localization/mapping/third_party/envs/engine/bin/python
```

地圖、定位檔、權重與原始影片打包成 `dog_drone_cage_files.zip`（約 2.3 GB），
在[同一個雲端資料夾](https://drive.google.com/drive/folders/1Kilru1x8vpby-p2cWnA3VuMA3jl-o7mw)下載。
**安裝完成後**才在 repo 根目錄解壓（先解壓會讓安裝程式把 EDM 裝錯位置）：

```bash
unzip -o dog_drone_cage_files.zip -d .
```

| zip 內路徑 | 內容 |
|---|---|
| `data/` | 空拍與機器狗的定位地圖、稠密點雲、逐幀定位結果、兩張地圖的對齊 |
| `videos/` | 空拍 `P2560256.MP4`、`機器狗同時.mp4` |
| `wulai-sfm-localization/…` | BoQ 與 EDM 權重 |

## 使用

```bash
$PY build_viewer.py                     # 由定位結果重建畫面資料（stream_viewer/）
$PY stream_viewer.py                    # http://127.0.0.1:8020/
$PY localize.py drone                   # 重新定位（依影片實際速度執行）
$PY localize.py dog
$PY align_dog.py                        # 重算機器狗地圖到空拍地圖的對齊
$PY sync_videos.py                      # 由狗畫面裡的空拍機重算兩支影片的時間差
```

從影片重建地圖（完成後 `localize.py` 在 `data/site_export/` 不存在時會自動匯出場域）：

```bash
M=wulai-sfm-localization/mapping
$M/run.sh <只放空拍影片的資料夾> --intrinsics calib/drone_camera.json --out data/out --name cage --dense
$M/run.sh <只放機器狗影片的資料夾> --intrinsics calib/go2_camera.json --out data/out_dog --name dog
```

重建後需要重新點選浮筒（`align_dog.py` 裡的像素座標對應目前這兩支影片）。

## 做法與限制

- 機器狗在甲板高度，直接用空拍地圖定位是 0%（4287 幀全部 LOST），所以先用狗自己的影片建圖定位，
  再用兩邊都看得到的浮筒算出兩張地圖的相似變換。
- 空拍機是用建圖用的同一支影片定位，成功率不代表精度；機器狗位置沒有外部量測可比對。
- `calib/`：兩台相機內參；`go2_camera.json` 另含相機到機身的外參（Unitree URDF）。
- 路徑可用環境變數覆蓋：`CAGE_DATA`、`CAGE_VIDEOS`、`CAGE_WULAI`、`CAGE_EDM`。
