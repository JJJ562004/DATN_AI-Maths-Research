# ============================================================ BẢNG MÀU
#  hình mạng nơ-ron vẽ trong giao_dien_chung.py (hàm ve_mang_svg) có hai màu riêng MAU_SANG và MAU_PHU)
MAU_CHINH = "#0F766E"            #nút, tab đang chọn, đầu trang, thanh tiến độ + sửa primary color trong config.toml
MAU_SANG = "#14B8A6"             #viền khi rê chuột, nhóm tham số, phần sáng của dải màu
MAU_PHU = "#F97316"              #màu phụ, các số liệu
MAU_CHU_TREN_NEN = "#fff"        #đầu trang, nút, tab đang chọn, menu đang chọn
MAU_XAM = "#808080"              #viền và nền thẻ
MAU_BONG = "#000"                #màu đổ bóng
MAU_XONG_CHU = "#15803d"         #chữ khi một việc đã xong
MAU_XONG_NEN = "#22C55E"         #nền khi một việc đã xong
MAU_CHU_SVG = "#8a8a8a"          #chữ trong hình mạng nơ-ron
MAU_NEN_SIDEBAR_SANG = "#EAF7F5" #nền thanh bên trên (giao diện sáng)
MAU_NEN_SIDEBAR_TOI = "#10201E"  #nền thanh bên trên (giao diện tối)

GRADIENT_CHINH = f"linear-gradient(135deg,{MAU_CHINH},{MAU_SANG})"   #dải màu của đầu trang, logo, nút chính


def rgba(mau, do_dac_alpha):
    #Đổi mã màu hex thành 'rgba(r,g,b,do_dac_alpha)' để dùng làm màu trong suốt
    mau = mau.lstrip('#')
    if len(mau) == 3:
        mau = ''.join(c * 2 for c in mau)
    r, g, b = int(mau[0:2], 16), int(mau[2:4], 16), int(mau[4:6], 16)
    return f'rgba({r},{g},{b},{do_dac_alpha})'


# ============================================================ CSS CHÍNH (nền, sidebar, nút, tab, hero, bảng điều khiển)
CSS = f"""
:root {{ --mau-chinh:{MAU_CHINH}; --mau-sang:{MAU_SANG}; --mau-phu:{MAU_PHU}; --vien:{rgba(MAU_XAM,'.22')}; --nen-the:{rgba(MAU_XAM,'.07')}; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1300px; animation: hien-dan .35s ease both; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
@keyframes hien-dan {{ from {{ opacity:0; transform:translateY(8px); }} to {{ opacity:1; transform:none; }} }}

/* thanh bên */
section[data-testid="stSidebar"] {{ border-right: 1px solid var(--vien); }}
section[data-testid="stSidebar"] .block-container {{ animation:none; }}
.thuong-hieu {{ display:flex; align-items:center; gap:10px; padding:4px 2px 10px 2px; }}
.thuong-hieu .logo {{ width:38px; height:38px; border-radius:11px; display:flex; align-items:center; justify-content:center;
  font-size:20px; background:linear-gradient(135deg,var(--mau-chinh),var(--mau-sang)); box-shadow:0 4px 12px {rgba(MAU_CHINH,'.35')}; }}
.thuong-hieu .ten {{ font-weight:700; font-size:1.02rem; line-height:1.15; }}
.thuong-hieu .phu {{ font-size:.74rem; opacity:.65; }}
.nhom-thong-so {{ font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; opacity:.6; margin:14px 0 2px 2px; font-weight:600; }}
section[data-testid="stSidebar"] div[data-testid="stExpander"] {{ border-radius:12px; border:1px solid var(--vien); }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{ border-radius:10px; }}

/* nút */
section[data-testid="stSidebar"] .stButton > button {{ width:100%; }}
.stButton > button, .stDownloadButton > button {{ border-radius:12px; font-weight:600; transition: transform .12s ease, box-shadow .12s ease; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ transform:translateY(-1px); box-shadow:0 6px 14px {rgba(MAU_BONG,'.14')}; }}
.stButton > button[kind="primary"] {{ background:linear-gradient(135deg,var(--mau-chinh),var(--mau-sang)); border:none; color:{MAU_CHU_TREN_NEN};
  box-shadow:0 6px 16px {rgba(MAU_CHINH,'.35')}; }}

/* thẻ số liệu của Streamlit */
div[data-testid="stMetric"] {{ background:var(--nen-the); border:1px solid var(--vien); border-radius:14px; padding:14px 16px;
  transition: transform .15s ease, box-shadow .15s ease; }}
div[data-testid="stMetric"]:hover {{ transform:translateY(-2px); box-shadow:0 8px 18px {rgba(MAU_BONG,'.10')}; }}

/* ---- tab dạng viên thuốc ---- */
[data-testid="stTabs"] [data-baseweb="tab-list"], .stTabs [data-baseweb="tab-list"] {{
  gap:8px; flex-wrap:wrap; border-bottom:none; padding:6px 0 12px}}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{display:none !important}}
[data-baseweb="tab"] {{height:auto; padding:.5rem 1.15rem; border-radius:999px; background:{rgba(MAU_XAM,'.08')};
  border:1px solid {rgba(MAU_XAM,'.22')}; transition:all .15s}}
[data-baseweb="tab"]:hover {{background:{rgba(MAU_SANG,'.14')}; border-color:{MAU_SANG}}}
[data-baseweb="tab"] p {{font-size:.9rem; font-weight:600; margin:0}}
[data-baseweb="tab"][aria-selected="true"] {{background:{MAU_CHINH}; border-color:{MAU_CHINH}; box-shadow:0 4px 12px {rgba(MAU_CHINH,'.3')}}}
[data-baseweb="tab"][aria-selected="true"] p {{color:{MAU_CHU_TREN_NEN} !important}}

/* hero dùng chung cho mọi trang */
.hero {{position:relative; overflow:hidden; text-align:center; padding:2.2rem 1.5rem 2rem; margin-bottom:1.2rem;
  border-radius:20px; background:{GRADIENT_CHINH}; box-shadow:0 10px 28px {rgba(MAU_CHINH,'.22')}}}
.hero::before, .hero::after {{content:""; position:absolute; border-radius:50%; background:{rgba(MAU_CHU_TREN_NEN,'.10')}}}
.hero::before {{width:260px; height:260px; top:-120px; right:-70px}}
.hero::after {{width:180px; height:180px; bottom:-90px; left:-50px}}
.hero > * {{position:relative; z-index:1}}
.hero .nhan-nho {{display:inline-block; font-size:.78rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase;
  color:{MAU_CHU_TREN_NEN}; background:{rgba(MAU_CHU_TREN_NEN,'.18')}; border:1px solid {rgba(MAU_CHU_TREN_NEN,'.35')}; padding:.3rem .9rem; border-radius:999px}}
.hero h1 {{color:{MAU_CHU_TREN_NEN} !important; font-size:2rem !important; line-height:1.2; font-weight:800;
  margin:.4rem 0 .5rem !important; padding:0 !important}}
.hero p {{color:{rgba(MAU_CHU_TREN_NEN,'.9')} !important; font-size:1rem; max-width:720px; margin:0 auto .8rem}}
.hero .huy-hieu {{display:inline-block; margin:.25rem .3rem 0; padding:.3rem .9rem; border-radius:999px; font-size:.82rem;
  font-weight:600; line-height:1.2; background:{rgba(MAU_CHU_TREN_NEN,'.18')}; color:{MAU_CHU_TREN_NEN}; border:1px solid {rgba(MAU_CHU_TREN_NEN,'.35')}}}

/* hero bản lớn cho trang chủ */
.hero.hero-lon {{padding:4rem 2rem 3.5rem; margin-bottom:1.5rem; border-radius:24px; box-shadow:0 12px 32px {rgba(MAU_CHINH,'.25')}}}
.hero.hero-lon::before {{width:320px; height:320px; top:-140px; right:-80px}}
.hero.hero-lon::after {{width:220px; height:220px; bottom:-110px; left:-60px}}
.hero.hero-lon h1 {{font-size:3.2rem !important; margin:1rem 0 .6rem !important}}
.hero.hero-lon p {{font-size:1.15rem; max-width:640px; margin-bottom:1.2rem}}
@media (max-width:760px) {{.hero {{padding:1.6rem 1rem}} .hero h1 {{font-size:1.6rem !important}}
  .hero.hero-lon {{padding:2.5rem 1rem}} .hero.hero-lon h1 {{font-size:2.1rem !important}}}}

/* thẻ chức năng trang tổng quan */
.luoi-the {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:14px; margin:6px 0 18px 0; }}
.the {{ background:var(--nen-the); border:1px solid var(--vien); border-radius:16px; padding:18px 18px 16px 18px;
  transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease; }}
.the:hover {{ transform:translateY(-4px); box-shadow:0 12px 26px {rgba(MAU_BONG,'.12')}; border-color:var(--mau-sang); }}
.the .bieu-tuong {{ font-size:1.7rem; margin-bottom:6px; }}
.the h4 {{ margin:0 0 4px 0; font-size:1.02rem; }}
.the p {{ margin:0; font-size:.86rem; opacity:.78; }}

/* bảng điều khiển huấn luyện trực tiếp */
.pill {{ display:inline-flex; align-items:center; gap:9px; padding:7px 16px; border-radius:999px; font-weight:600; font-size:.9rem;
  background:{rgba(MAU_CHINH,'.12')}; color:var(--mau-chinh); border:1px solid {rgba(MAU_CHINH,'.25')}; margin-bottom:8px; }}
.pill.xong {{ background:{rgba(MAU_XONG_NEN,'.14')}; color:{MAU_XONG_CHU}; border-color:{rgba(MAU_XONG_NEN,'.3')}; }}
.cham {{ width:10px; height:10px; border-radius:50%; background:var(--mau-sang); animation: nhap 1.2s infinite; }}
@keyframes nhap {{ 0%{{box-shadow:0 0 0 0 {rgba(MAU_SANG,'.75')}}} 70%{{box-shadow:0 0 0 10px {rgba(MAU_SANG,'0')}}} 100%{{box-shadow:0 0 0 0 {rgba(MAU_SANG,'0')}}} }}
.tien-do {{ height:12px; border-radius:999px; background:var(--vien); overflow:hidden; margin:2px 0 12px 0; }}
.tien-do > div {{ height:100%; border-radius:999px; transition: width .35s ease;
  background:repeating-linear-gradient(45deg,{MAU_CHINH},{MAU_CHINH} 10px,{MAU_SANG} 10px,{MAU_SANG} 20px); background-size:28px 28px; animation: soc .8s linear infinite; }}
@keyframes soc {{ to {{ background-position:28px 0; }} }}
.luoi-kpi {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-bottom:10px; }}
.kpi {{ background:var(--nen-the); border:1px solid var(--vien); border-radius:14px; padding:10px 14px; animation: hien-dan .3s ease both; }}
.kpi .nhan {{ font-size:.74rem; opacity:.65; text-transform:uppercase; letter-spacing:.05em; }}
.kpi .so {{ font-size:1.45rem; font-weight:700; line-height:1.25; }}
.kpi .phu {{ font-size:.74rem; opacity:.6; }}
.khung-mang {{ border:1px solid var(--vien); border-radius:16px; background:var(--nen-the); padding:6px 8px 2px 8px; }}
.khung-mang img {{ width:100%; height:auto; display:block; }}
.mang-chu {{ font-size:11px; fill:currentColor; opacity:.7; text-anchor:middle; }}
.canh-dong {{ stroke-dasharray:5 7; animation: dong 1.1s linear infinite; }}
@keyframes dong {{ to {{ stroke-dashoffset:-24; }} }}
.no-ron {{ animation: dap 1.8s ease-in-out infinite; transform-box:fill-box; transform-origin:center; }}
@keyframes dap {{ 50% {{ transform:scale(1.22); }} }}
"""

# hình mạng nơ-ron SVG
CSS_SVG = (
    f'.mang-chu{{font:11px sans-serif;fill:{MAU_CHU_SVG};text-anchor:middle}}'
    f'.canh-dong{{stroke-dasharray:5 7;animation:dong 1.1s linear infinite}}@keyframes dong{{to{{stroke-dashoffset:-24}}}}'
    f'.no-ron{{animation:dap 1.8s ease-in-out infinite;transform-box:fill-box;transform-origin:center}}'
    f'@keyframes dap{{50%{{transform:scale(1.22)}}}}')

TONG_QUAN_ICON = ''

# ============================================================ CSS THÊM
CSS_THEM = f"""
div[data-testid="stVerticalBlockBorderWrapper"]:has(.the-chuc-nang) {{ position: relative; border-radius: 16px; background: var(--nen-the);
  transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease; }}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.the-chuc-nang):hover {{ transform: translateY(-4px); box-shadow: 0 12px 26px {rgba(MAU_BONG,'.12')}; border-color: var(--mau-sang); }}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.the-chuc-nang) a {{ font-weight: 600; color: var(--mau-chinh); }}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.the-chuc-nang) a::after {{ content: ''; position: absolute; inset: 0; border-radius: 16px; }}
.the-chuc-nang .bieu-tuong {{ font-size: 1.7rem; margin-bottom: 6px; }}
.the-chuc-nang h4 {{ margin: 0 0 4px 0; font-size: 1.02rem; }}
.the-chuc-nang p {{ margin: 0; font-size: .86rem; opacity: .78; }}
.viec {{ font-size: .85rem; margin: 4px 0 8px 0; }}
.viec .tien-do {{ height: 8px; margin: 4px 0 0 0; }}
"""

# ============================================================ CSS TRANG CHỦ + SIDEBAR + NHÓM THAM SỐ
CSS_TRANG_CHU = f'''
/* bỏ biểu tượng liên kết cạnh tiêu đề */
[data-testid="stHeaderActionElements"], .stHeading a, h1 a, h2 a, h3 a, h4 a {{display:none !important}}

/* nút mở sidebar dạng "Menu" */
[data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {{
  position:fixed !important; top:.8rem; left:.8rem; z-index:1000002; pointer-events:auto;
  background:{MAU_CHINH} !important; color:{MAU_CHU_TREN_NEN} !important; border-radius:999px; padding:.3rem .9rem .3rem .6rem;
  box-shadow:0 4px 14px {rgba(MAU_CHINH,'.35')}; display:flex; align-items:center; cursor:pointer}}
[data-testid="collapsedControl"]::after, [data-testid="stSidebarCollapsedControl"]::after,
[data-testid="stExpandSidebarButton"]::after {{content:"Menu"; font-weight:600; margin-left:.3rem; color:{MAU_CHU_TREN_NEN}}}
[data-testid="collapsedControl"] *, [data-testid="stSidebarCollapsedControl"] *, [data-testid="stExpandSidebarButton"] * {{
  color:{MAU_CHU_TREN_NEN} !important; fill:{MAU_CHU_TREN_NEN} !important}}
header[data-testid="stHeader"] {{background:transparent; pointer-events:none}}
[data-testid="stDecoration"], [data-testid="stToolbarActions"], [data-testid="stMainMenu"],
[data-testid="stAppDeployButton"], .stDeployButton {{display:none}}

/* quy trình 3 bước */
.buoc {{display:flex; gap:.8rem; align-items:flex-start; padding:.4rem 0 1.4rem 0}}
.buoc .so {{flex:0 0 2rem; height:2rem; border-radius:50%; background:{MAU_CHINH}; color:{MAU_CHU_TREN_NEN}; font-weight:700;
  display:flex; align-items:center; justify-content:center}}
.buoc .ten {{font-weight:700}}
.buoc .mo-ta {{font-size:.9rem; opacity:.7}}

/* ---- sidebar ---- */
section[data-testid="stSidebar"] {{background-color:{rgba(MAU_SANG,'.04')}; border-right:1px solid var(--vien);
  background-image:linear-gradient(180deg,{rgba(MAU_SANG,'.12')} 0,{rgba(MAU_SANG,'0')} 240px);
  box-shadow:2px 0 18px {rgba(MAU_BONG,'.04')}}}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{gap:.75rem}}
section[data-testid="stSidebar"] ::-webkit-scrollbar {{width:6px}}
section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb {{background:{rgba(MAU_XAM,'.35')}; border-radius:6px}}
@media (max-width: 768px) {{
  section[data-testid="stSidebar"] {{background-color:{MAU_NEN_SIDEBAR_SANG} !important; backdrop-filter:none}}
}}
@media (max-width: 768px) and (prefers-color-scheme: dark) {{
  section[data-testid="stSidebar"] {{background-color:{MAU_NEN_SIDEBAR_TOI} !important}}
}}

/* thẻ tên đề tài ở đầu sidebar */
[data-testid="stSidebarNav"]::before {{content:"Toán học trong AI"; display:block; margin:.2rem .2rem 1.1rem;
  padding:1rem 1.1rem; border-radius:14px; color:{MAU_CHU_TREN_NEN}; font-size:1.1rem; font-weight:800; text-align:center;
  background:{GRADIENT_CHINH}; box-shadow:0 6px 16px {rgba(MAU_CHINH,'.3')}}}

/* menu trang */
[data-testid="stNavSectionHeader"] {{font-size:.72rem !important; letter-spacing:.08em; text-transform:uppercase;
  opacity:.6; font-weight:700; padding-top:.9rem}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{border-radius:10px; padding:.45rem .8rem; margin:2px 0;
  border-left:3px solid transparent; transition:background .15s}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{background:{rgba(MAU_SANG,'.14')};
  border-left-color:{rgba(MAU_SANG,'.6')}}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {{background:{MAU_CHINH} !important;
  border-left-color:{MAU_SANG}}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] * {{color:{MAU_CHU_TREN_NEN} !important; font-weight:600}}

/* nhóm tham số */
.nhom-thong-so {{display:flex; align-items:center; gap:.6rem; margin:1.3rem 0 .4rem 0; padding:.4rem .7rem;
  font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:{MAU_SANG} !important; opacity:1;
  background:{rgba(MAU_SANG,'.10')}; border:none; border-left:3px solid {MAU_SANG}; border-radius:6px}}
.nhom-thong-so::after {{content:""; flex:1; height:1px; background:var(--vien)}}
section[data-testid="stSidebar"] label p {{font-size:.86rem; font-weight:600}}
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="base-input"] {{border-radius:10px; background:var(--nen-the)}}
section[data-testid="stSidebar"] hr {{margin:1.2rem 0 1rem; border-color:var(--vien)}}

/* khung "Tác vụ nền" */
.viec {{background:var(--nen-the); border:1px solid var(--vien); border-radius:10px; padding:.6rem .8rem}}

/* mô tả dài trong hero: căn đều hai bên */
.hero p.dai {{text-align:justify; text-justify:inter-word; text-wrap:wrap; max-width:800px; margin:1.2rem auto;
  padding:1.1rem .2rem; font-size:.97rem; line-height:1.8; letter-spacing:.005em; color:{rgba(MAU_CHU_TREN_NEN,'.94')} !important;
  background:none; border:none; border-radius:0; backdrop-filter:none;
  border-top:1px solid {rgba(MAU_CHU_TREN_NEN,'.28')}; border-bottom:1px solid {rgba(MAU_CHU_TREN_NEN,'.28')}}}
'''

# ============================================================ CSS CHÂN TRANG
CSS_CHAN_TRANG = f"""
.chan-trang {{ position:relative; overflow:hidden; margin-top:3rem; padding:1.6rem 1.5rem; border-radius:20px; text-align:center;
  font-size:.85rem; line-height:1.8; background:{GRADIENT_CHINH}; color:{MAU_CHU_TREN_NEN}; box-shadow:0 10px 28px {rgba(MAU_CHINH,'.22')}; }}
.chan-trang::before {{ content:""; position:absolute; width:200px; height:200px; top:-100px; right:-50px; border-radius:50%;
  background:{rgba(MAU_CHU_TREN_NEN,'.10')}; }}
.chan-trang > * {{ position:relative; z-index:1; }}
.chan-trang .de-tai {{ font-weight:700; font-size:.95rem; margin-bottom:.2rem; }}
.chan-trang .dong {{ color:{rgba(MAU_CHU_TREN_NEN,'.9')}; }}
.chan-trang a {{ color:{MAU_CHU_TREN_NEN}; font-weight:700; text-decoration:underline; text-underline-offset:3px; }}
.chan-trang a:hover {{ opacity:.85; }}
"""
