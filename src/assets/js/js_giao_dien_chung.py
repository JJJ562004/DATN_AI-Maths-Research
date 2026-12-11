TU_DIEN_BANG = {
    'Sort ascending': 'Sắp xếp tăng dần', 'Sort descending': 'Sắp xếp giảm dần', 'Clear sort': 'Bỏ sắp xếp',
    'Statistics': 'Thống kê', 'Autosize': 'Tự điều chỉnh độ rộng', 'Pin column': 'Ghim cột',
    'Unpin column': 'Bỏ ghim cột', 'Hide column': 'Ẩn cột', 'Format': 'Định dạng',
    'Download as CSV': 'Tải về CSV','Download as PNG': 'Tải về PNG', 'Search': 'Tìm kiếm', 'Fullscreen': 'Toàn màn hình',
    'Exit fullscreen': 'Thoát toàn màn hình', 'Copy': 'Sao chép', 'Show data': 'Hiển thị dữ liệu', 'Show chart': 'Hiển thị biểu đồ',
}

MA_VIET_HOA = """
<script>
const tu = __TU__;
const cha = window.parent;
if (!cha.__daVietHoaBang) {
  cha.__daVietHoaBang = true;
  const doc = cha.document;
  const dich = (goc) => {
    if (goc.nodeType === 3) {
      const t = goc.nodeValue.trim();
      if (tu[t]) goc.nodeValue = goc.nodeValue.replace(t, tu[t]);
      return;
    }
    const duyet = doc.createTreeWalker(goc, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = duyet.nextNode())) {
      const t = n.nodeValue.trim();
      if (tu[t]) n.nodeValue = n.nodeValue.replace(t, tu[t]);
    }
  };
  new MutationObserver((ds) => ds.forEach(m => m.addedNodes.forEach(dich))).observe(doc.body, {childList: true, subtree: true});
}
</script>
"""