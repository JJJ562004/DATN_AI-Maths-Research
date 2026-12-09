import base64
import inspect
import io
import json
import pickle

import streamlit as st
import streamlit.components.v1 as components

_CHO_PHEP = {
    ('builtins', 'set'), ('builtins', 'frozenset'), ('builtins', 'dict'), ('builtins', 'list'),
    ('builtins', 'tuple'), ('builtins', 'slice'), ('builtins', 'range'), ('builtins', 'complex'),
    ('builtins', 'bytearray'), ('collections', 'OrderedDict'), ('collections', 'defaultdict'),
    ('numpy', 'ndarray'), ('numpy', 'dtype'),
    ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
    ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
    ('numpy.random._pickle', '__randomstate_ctor'), ('numpy.random._pickle', '__generator_ctor'),
    ('numpy.random._pickle', '__bit_generator_ctor'),
}


class DocAnToan(pickle.Unpickler):
    """Đọc file pkl an toàn"""
    def find_class(self, module, name):
        if (module, name) in _CHO_PHEP:
            return super().find_class(module, name)
        if '.' not in name:
            doi_tuong = super().find_class(module, name) if module.startswith(('src.', 'pandas', 'numpy.random')) else None
            if doi_tuong is not None:
                if module.startswith('src.') and (inspect.isclass(doi_tuong) or inspect.isfunction(doi_tuong)) \
                        and getattr(doi_tuong, '__module__', '').startswith('src.'):
                    return doi_tuong
                if module.startswith('numpy.random') and inspect.isclass(doi_tuong):
                    return doi_tuong
                if module.startswith('pandas') and (inspect.isclass(doi_tuong) or name.startswith(('_unpickle', '_new_', 'new_block', '__pyx_unpickle'))):
                    return doi_tuong
        raise pickle.UnpicklingError(f'Không cho phép dựng {module}.{name}')


def dong_goi(doi_tuong):
    return pickle.dumps(doi_tuong)


def mo_goi_tin_cay(du_lieu):
    return pickle.loads(du_lieu)


def mo_goi_tai_len(du_lieu):
    return DocAnToan(io.BytesIO(du_lieu)).load()


def tu_dong_tai_ve(khoa, ma, du_lieu, ten_tep):
    if st.session_state.get(khoa) == ma:
        return
    st.session_state[khoa] = ma
    b64 = base64.b64encode(du_lieu).decode('ascii')
    components.html(f'''<script>
    const bin = atob("{b64}");
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([arr], {{type: 'application/octet-stream'}}));
    const a = document.createElement('a');
    a.href = url; a.download = {json.dumps(ten_tep)};
    document.body.appendChild(a); a.click(); a.remove();
    </script>''', height=0)