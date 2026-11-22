CSS = """
:root { --mau-chinh:#0F766E; --mau-sang:#14B8A6; --mau-phu:#F97316; --vien:rgba(128,128,128,.22); --nen-the:rgba(128,128,128,.07); }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1300px; animation: hien-dan .35s ease both; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
@keyframes hien-dan { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:none; } }

/* thanh bên */
section[data-testid="stSidebar"] { border-right: 1px solid var(--vien); }
section[data-testid="stSidebar"] .block-container { animation:none; }
.thuong-hieu { display:flex; align-items:center; gap:10px; padding:4px 2px 10px 2px; }
.thuong-hieu .logo { width:38px; height:38px; border-radius:11px; display:flex; align-items:center; justify-content:center;
  font-size:20px; background:linear-gradient(135deg,var(--mau-chinh),var(--mau-sang)); box-shadow:0 4px 12px rgba(15,118,110,.35); }
.thuong-hieu .ten { font-weight:700; font-size:1.02rem; line-height:1.15; }
.thuong-hieu .phu { font-size:.74rem; opacity:.65; }
.nhom-thong-so { font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; opacity:.6; margin:14px 0 2px 2px; font-weight:600; }
section[data-testid="stSidebar"] div[data-testid="stExpander"] { border-radius:12px; border:1px solid var(--vien); }
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] { border-radius:10px; }

/* nút */
section[data-testid="stSidebar"] .stButton > button { width:100%; }
.stButton > button, .stDownloadButton > button { border-radius:12px; font-weight:600; transition: transform .12s ease, box-shadow .12s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { transform:translateY(-1px); box-shadow:0 6px 14px rgba(0,0,0,.14); }
.stButton > button[kind="primary"] { background:linear-gradient(135deg,var(--mau-chinh),var(--mau-sang)); border:none; color:#fff;
  box-shadow:0 6px 16px rgba(15,118,110,.35); }

/* thẻ số liệu của Streamlit */
div[data-testid="stMetric"] { background:var(--nen-the); border:1px solid var(--vien); border-radius:14px; padding:14px 16px;
  transition: transform .15s ease, box-shadow .15s ease; }
div[data-testid="stMetric"]:hover { transform:translateY(-2px); box-shadow:0 8px 18px rgba(0,0,0,.10); }

/* tab dạng viên thuốc */
.stTabs [data-baseweb="tab-list"] { gap:6px; flex-wrap:wrap; border-bottom:none; }
.stTabs [data-baseweb="tab"] { border-radius:999px; padding:6px 16px; height:auto; background:var(--nen-the); border:1px solid var(--vien); }
.stTabs [aria-selected="true"] { background:var(--mau-chinh) !important; color:#fff !important; border-color:var(--mau-chinh); }
.stTabs [aria-selected="true"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
div[data-testid="stDataFrame"] { border-radius:12px; overflow:hidden; border:1px solid var(--vien); }
div[data-testid="stExpander"] { border-radius:12px; }

/* banner đầu trang */
.hero { border-radius:20px; padding:26px 30px; margin-bottom:18px; color:#fff;
  background:linear-gradient(120deg,#0F766E 0%,#14B8A6 55%,#38BDF8 100%); background-size:200% 200%; animation: troi 12s ease infinite;
  box-shadow:0 10px 30px rgba(15,118,110,.28); }
.hero h1 { margin:0 0 6px 0; font-size:1.75rem; font-weight:750; color:#fff; padding:0; }
.hero p { margin:0 0 12px 0; opacity:.92; font-size:.98rem; max-width:900px; }
.hero .huy-hieu { display:inline-block; margin:0 8px 6px 0; padding:3px 12px; border-radius:999px; font-size:.78rem; font-weight:600;
  background:rgba(255,255,255,.20); border:1px solid rgba(255,255,255,.35); }
@keyframes troi { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }

/* thẻ chức năng trang tổng quan */
.luoi-the { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:14px; margin:6px 0 18px 0; }
.the { background:var(--nen-the); border:1px solid var(--vien); border-radius:16px; padding:18px 18px 16px 18px;
  transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease; }
.the:hover { transform:translateY(-4px); box-shadow:0 12px 26px rgba(0,0,0,.12); border-color:var(--mau-sang); }
.the .bieu-tuong { font-size:1.7rem; margin-bottom:6px; }
.the h4 { margin:0 0 4px 0; font-size:1.02rem; }
.the p { margin:0; font-size:.86rem; opacity:.78; }

/* bảng điều khiển huấn luyện trực tiếp */
.pill { display:inline-flex; align-items:center; gap:9px; padding:7px 16px; border-radius:999px; font-weight:600; font-size:.9rem;
  background:rgba(15,118,110,.12); color:var(--mau-chinh); border:1px solid rgba(15,118,110,.25); margin-bottom:8px; }
.pill.xong { background:rgba(34,197,94,.14); color:#15803d; border-color:rgba(34,197,94,.3); }
.cham { width:10px; height:10px; border-radius:50%; background:var(--mau-sang); animation: nhap 1.2s infinite; }
@keyframes nhap { 0%{box-shadow:0 0 0 0 rgba(20,184,166,.75)} 70%{box-shadow:0 0 0 10px rgba(20,184,166,0)} 100%{box-shadow:0 0 0 0 rgba(20,184,166,0)} }
.tien-do { height:12px; border-radius:999px; background:var(--vien); overflow:hidden; margin:2px 0 12px 0; }
.tien-do > div { height:100%; border-radius:999px; transition: width .35s ease;
  background:repeating-linear-gradient(45deg,#0F766E,#0F766E 10px,#14B8A6 10px,#14B8A6 20px); background-size:28px 28px; animation: soc .8s linear infinite; }
@keyframes soc { to { background-position:28px 0; } }
.luoi-kpi { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-bottom:10px; }
.kpi { background:var(--nen-the); border:1px solid var(--vien); border-radius:14px; padding:10px 14px; animation: hien-dan .3s ease both; }
.kpi .nhan { font-size:.74rem; opacity:.65; text-transform:uppercase; letter-spacing:.05em; }
.kpi .so { font-size:1.45rem; font-weight:700; line-height:1.25; }
.kpi .phu { font-size:.74rem; opacity:.6; }
.khung-mang { border:1px solid var(--vien); border-radius:16px; background:var(--nen-the); padding:6px 8px 2px 8px; }
.khung-mang img { width:100%; height:auto; display:block; }
.mang-chu { font-size:11px; fill:currentColor; opacity:.7; text-anchor:middle; }
.canh-dong { stroke-dasharray:5 7; animation: dong 1.1s linear infinite; }
@keyframes dong { to { stroke-dashoffset:-24; } }
.no-ron { animation: dap 1.8s ease-in-out infinite; transform-box:fill-box; transform-origin:center; }
@keyframes dap { 50% { transform:scale(1.22); } }
"""

CSS_SVG = (
    '.mang-chu{font:11px sans-serif;fill:#8a8a8a;text-anchor:middle}'
    '.canh-dong{stroke-dasharray:5 7;animation:dong 1.1s linear infinite}@keyframes dong{to{stroke-dashoffset:-24}}'
    '.no-ron{animation:dap 1.8s ease-in-out infinite;transform-box:fill-box;transform-origin:center}'
    '@keyframes dap{50%{transform:scale(1.22)}}')

TONG_QUAN_ICON = ''

CSS_THEM = """
@media (min-width: 992px) {
  section[data-testid="stSidebar"] { transform: none !important; margin-left: 0 !important; min-width: 300px !important; visibility: visible !important; }
  [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none !important; }
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.the-chuc-nang) { position: relative; border-radius: 16px; background: var(--nen-the);
  transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.the-chuc-nang):hover { transform: translateY(-4px); box-shadow: 0 12px 26px rgba(0,0,0,.12); border-color: var(--mau-sang); }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.the-chuc-nang) a { font-weight: 600; color: var(--mau-chinh); }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.the-chuc-nang) a::after { content: ''; position: absolute; inset: 0; border-radius: 16px; }
.the-chuc-nang .bieu-tuong { font-size: 1.7rem; margin-bottom: 6px; }
.the-chuc-nang h4 { margin: 0 0 4px 0; font-size: 1.02rem; }
.the-chuc-nang p { margin: 0; font-size: .86rem; opacity: .78; }
.viec { font-size: .85rem; margin: 4px 0 8px 0; }
.viec .tien-do { height: 8px; margin: 4px 0 0 0; }
"""

CSS_TRANG_CHU = '''
/* bỏ biểu tượng liên kết hiện cạnh tiêu đề */
[data-testid="stHeaderActionElements"], .stHeading a, h1 a, h2 a, h3 a, h4 a, [data-testid="StyledLinkIconContainer"] svg {display:none !important}
.gioi-thieu {border-left:4px solid #14B8A6; padding:2px 0 2px 14px; margin:6px 0 14px 0}
.gioi-thieu .tieu-de {font-size:1.05rem; font-weight:700}
.gt-o {padding:4px 2px}
.gt-o .nhan {font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:#14B8A6}
.gt-o .nd {font-size:.95rem; margin-top:2px}
.the-don {padding:2px 0 8px 0}
.the-don .ten {font-size:1.1rem; font-weight:700}
.the-don .mo-ta {font-size:.9rem; opacity:.75; margin-top:2px}

/* nút "Mở trang" dạng hộp */
[data-testid="stPageLink"] a {display:flex; justify-content:center; align-items:center; border:1.5px solid #14B8A6;
  border-radius:10px; padding:.55rem 1rem; background:rgba(20,184,166,.08); text-decoration:none; transition:all .15s}
[data-testid="stPageLink"] a:hover {background:#0F766E; border-color:#0F766E}
[data-testid="stPageLink"] a:hover * {color:#fff !important}
[data-testid="stPageLink"] a p {font-weight:600; margin:0}
/* ---- nút mở sidebar dạng "☰ Menu" ---- */
[data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {
  position:fixed !important; top:.8rem; left:.8rem; z-index:1000002; pointer-events:auto;
  background:#0F766E !important; color:#fff !important; border-radius:999px; padding:.3rem .9rem .3rem .6rem;
  box-shadow:0 4px 14px rgba(15,118,110,.35); display:flex; align-items:center; cursor:pointer}
[data-testid="collapsedControl"]::after, [data-testid="stSidebarCollapsedControl"]::after,
[data-testid="stExpandSidebarButton"]::after {content:"Menu"; font-weight:600; margin-left:.3rem; color:#fff}
[data-testid="collapsedControl"] *, [data-testid="stSidebarCollapsedControl"] *, [data-testid="stExpandSidebarButton"] * {
  color:#fff !important; fill:#fff !important}
header[data-testid="stHeader"] {background:transparent; pointer-events:none}
[data-testid="stToolbar"], [data-testid="stDecoration"] {display:none}

/* ---- thanh đầu trang ---- */
.st-key-thanh_dau {position:sticky; top:0; z-index:999; padding:.5rem 0 .5rem 5.5rem; margin-bottom:1rem;
  background:rgba(255,255,255,.92); backdrop-filter:blur(8px); border-bottom:1px solid rgba(128,128,128,.2)}
@media (prefers-color-scheme: dark) {.st-key-thanh_dau {background:rgba(14,17,23,.92)}}
.logo-dau {display:flex; align-items:center; gap:.6rem; font-size:1.05rem}
.logo-dau .logo {width:30px; height:30px; display:inline-flex}
.st-key-thanh_dau [data-testid="stPageLink"] a, .st-key-chan_trang [data-testid="stPageLink"] a {
  border:none; background:transparent; justify-content:flex-start; padding:.2rem 0}
.st-key-thanh_dau [data-testid="stPageLink"] a {justify-content:center}
.st-key-thanh_dau [data-testid="stPageLink"] a:hover, .st-key-chan_trang [data-testid="stPageLink"] a:hover {background:transparent}
.st-key-thanh_dau [data-testid="stPageLink"] a:hover *, .st-key-chan_trang [data-testid="stPageLink"] a:hover * {color:#14B8A6 !important}

/* ---- hero, số liệu ---- */
.hero-lon {padding:3rem 0 1rem 0; text-align:center}
.hero-lon .nhan-nho {display:inline-block; font-size:.8rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
  color:#0F766E; background:rgba(20,184,166,.12); padding:.25rem .8rem; border-radius:999px}
.hero-lon h1 {font-size:3rem; line-height:1.15; margin:.8rem 0 .5rem 0}
.hero-lon p {font-size:1.1rem; opacity:.75; margin:0}
.st-key-cta_chinh [data-testid="stPageLink"] a {background:#0F766E; border-color:#0F766E}
.st-key-cta_chinh [data-testid="stPageLink"] a * {color:#fff !important}
.dai-so {display:flex; justify-content:center; gap:3rem; flex-wrap:wrap; padding:1.5rem 0 2rem 0}
.dai-so .so {font-size:2rem; font-weight:800; color:#14B8A6; text-align:center}
.dai-so .nh {font-size:.85rem; opacity:.7; text-align:center}
.muc-tieu-de {font-size:1.4rem; font-weight:800; margin:2rem 0 .8rem 0}

/* ---- chân trang ---- */
.chan-vach {border-top:1px solid rgba(128,128,128,.25); margin-top:3rem}
.chan-tieu-de {font-weight:700; margin:1.2rem 0 .4rem 0}
.chan-mo-ta {font-size:.9rem; opacity:.7; margin-top:.4rem}
.chan-cn {font-size:.9rem; opacity:.8; line-height:1.8}
.chan-ban-quyen {border-top:1px solid rgba(128,128,128,.2); margin-top:1.5rem; padding:1rem 0; text-align:center;
  font-size:.8rem; opacity:.6}
'''