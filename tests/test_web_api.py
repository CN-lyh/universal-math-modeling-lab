# -*- coding: utf-8 -*-
"""建模实验台 Web API 测试（标准库 unittest，零第三方依赖）。

运行：python -m unittest tests.test_web_api -v
"""
import json
import os
import sys
import threading
import time
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import web_app

MC_MIN = web_app.MIN_N_MC


class WebApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(('127.0.0.1', 0), web_app.Handler)
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()
        cls.base = 'http://127.0.0.1:%d' % cls.port

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    # ---------- 工具 ----------
    def req(self, method, path, body=None):
        conn = HTTPConnection('127.0.0.1', self.port, timeout=60)
        headers = {}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        conn.request(method, path, body=data, headers=headers)
        res = conn.getresponse()
        raw = res.read()
        conn.close()
        try:
            parsed = json.loads(raw.decode('utf-8')) if raw else None
        except ValueError:
            parsed = None
        return res.status, parsed

    def wait_job(self, job_id, timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st, body = self.req('GET', '/api/job/' + job_id)
            self.assertEqual(st, 200)
            if body['status'] in ('done', 'error'):
                return body
            time.sleep(0.5)
        self.fail('job 超时未完成')

    # ---------- health / examples ----------
    def test_health(self):
        st, body = self.req('GET', '/api/health')
        self.assertEqual(st, 200)
        self.assertTrue(body['ok'])
        self.assertEqual(body['mc_min'], MC_MIN)
        self.assertEqual(body['engine'], 'math-model-runner')
        self.assertIn('cond', body['targets'])
        self.assertEqual(body['model_provider'], 'local')

    def test_examples(self):
        st, body = self.req('GET', '/api/examples')
        self.assertEqual(st, 200)
        self.assertTrue(body['ok'])
        self.assertGreaterEqual(len(body['examples']), 5)
        for ex in body['examples']:
            self.assertIn('spec', ex)
            self.assertIn('name', ex['spec'])
            self.assertIn('target', ex['spec'])

    # ---------- 自动建模 ----------
    def test_model_supported_spheres(self):
        q = '在 500×500×500 的空间中随机放置半径 30 的球形颗粒，研究 x- 到 x+ 是否形成导电通路'
        st, body = self.req('POST', '/api/model', {'question': q})
        self.assertEqual(st, 200)
        self.assertTrue(body['supported'])
        self.assertEqual(body['model_type'], 'geometry.monte_carlo')
        self.assertGreaterEqual(body['confidence'], 0.6)
        spec = body['spec']
        # 统一 ModelSpec：几何参数内嵌 parameters，target 保持顶层
        self.assertEqual(spec['model_type'], 'geometry.monte_carlo')
        self.assertEqual(spec['schema_version'], '1.0')
        self.assertEqual(spec['parameters']['dim'], 3)
        self.assertEqual(spec['parameters']['box'], 500.0)
        self.assertEqual(spec['parameters']['entities'][0]['type'], 'sph')
        self.assertEqual(spec['parameters']['entities'][0]['r'], 30.0)
        self.assertEqual(spec['target']['type'], 'cond')
        self.assertEqual(spec['target']['faces']['A'], ['x-'])
        self.assertEqual(spec['target']['faces']['B'], ['x+'])
        self.assertTrue(spec['simulation']['enabled'])
        # 兼容层：legacy_spec 保留旧结构
        self.assertEqual(body['legacy_spec']['dim'], 3)
        # 默认值必须全部列出（不默默编造）
        self.assertGreaterEqual(len(body['assumptions']), 5)
        joined = '\n'.join(body['assumptions'])
        for key in ('盒长', '周期', 'delta', '蒙特卡洛', '种子'):
            self.assertIn(key, joined, 'assumptions 应列出默认值: ' + key)
        # 解析结果必须能通过引擎校验
        self.assertIsNotNone(web_app.gk.parse_spec(body['legacy_spec']))

    def test_model_2d_coverage(self):
        q = '二维平面上随机放置半径 30 的传感器圆盘，用 300 个检测点统计覆盖率随数量变化'
        st, body = self.req('POST', '/api/model', {'question': q})
        self.assertEqual(st, 200)
        self.assertTrue(body['supported'])
        self.assertEqual(body['model_type'], 'geometry.monte_carlo')
        spec = body['spec']
        self.assertEqual(spec['parameters']['dim'], 2)
        self.assertEqual(spec['target']['type'], 'coverage')
        self.assertEqual(spec['target']['K'], 300)
        self.assertEqual(spec['parameters']['periodic'], [1])
        self.assertEqual(spec['parameters']['grid']['var'], 'count')
        self.assertIsNotNone(web_app.gk.parse_spec(body['legacy_spec']))

    def test_model_cond_keywords(self):
        for kw in ('导通概率', '导电通路', '贯通性', '连通性', '渗流'):
            q = '在 500 的空间中放 60 个半径 30 的球，研究%s随体积分数变化' % kw
            st, body = self.req('POST', '/api/model', {'question': q})
            self.assertEqual(st, 200)
            self.assertTrue(body['supported'], '关键词应识别 cond: ' + kw)
            self.assertEqual(body['spec']['target']['type'], 'cond', kw)

    def test_model_math_supported(self):
        # 方程现已实现：不再返回「暂不支持」，而是路由到 equation.univariate
        q = '求方程 x^2 - 3x + 2 = 0 的根'
        st, body = self.req('POST', '/api/model', {'question': q})
        self.assertEqual(st, 200)
        self.assertTrue(body['supported'])
        self.assertEqual(body['model_type'], 'equation.univariate')
        self.assertGreaterEqual(body['confidence'], 0.6)
        spec = body['spec']
        self.assertEqual(spec['model_type'], 'equation.univariate')
        self.assertIn('f', spec['parameters'])
        # 骨架是真实可运行的示例（有求解器背书）
        self.assertIn('x0', spec['parameters'])
        self.assertGreaterEqual(len(body['assumptions']), 1)
        self.assertTrue(body['warnings'])

    def test_model_no_target_kw(self):
        q = '今天天气怎么样'
        st, body = self.req('POST', '/api/model', {'question': q})
        self.assertEqual(st, 200)
        self.assertFalse(body['supported'])

    def test_model_empty_question(self):
        st, body = self.req('POST', '/api/model', {'question': ''})
        self.assertEqual(st, 400)
        self.assertFalse(body['ok'])
        self.assertIn('question', body['error'])

    # ---------- run：强制 n >= 500 ----------
    def test_run_rejects_small_n(self):
        spec = {'name': 't', 'dim': 3, 'box': 400.0, 'periodic': [1, 2],
                'entities': [{'type': 'sph', 'r': 30.0, 'count': 20}],
                'target': {'type': 'cond',
                           'faces': {'A': ['x-'], 'B': ['x+']}},
                'mc': {'n': 100}}
        st, body = self.req('POST', '/api/run', {'spec': spec})
        self.assertEqual(st, 400)
        self.assertFalse(body['ok'])
        self.assertIn('500', body['error'])
        self.assertIn('mc.n', body['error'])

    def test_run_rejects_invalid_json(self):
        conn = HTTPConnection('127.0.0.1', self.port, timeout=10)
        conn.request('POST', '/api/run', body=b'{bad json', headers={
            'Content-Type': 'application/json'})
        res = conn.getresponse()
        raw = res.read().decode('utf-8')
        conn.close()
        self.assertEqual(res.status, 400)
        body = json.loads(raw)
        self.assertIn('JSON 解析失败', body['error'])
        self.assertIn('行', body['error'])

    def test_run_rejects_spec_validation(self):
        spec = {'name': 't', 'dim': 3, 'periodic': [1, 2],
                'entities': [{'type': 'sph', 'r': 30.0, 'count': 20}],
                'target': {'type': 'cond',
                           'faces': {'A': ['x-'], 'B': ['x+']}},
                'mc': {'n': 500}}            # box 缺失
        st, body = self.req('POST', '/api/run', {'spec': spec})
        self.assertEqual(st, 400)
        self.assertFalse(body['ok'])
        self.assertIn('不合法', body['error'])

    def test_run_rejects_bad_dim(self):
        spec = {'name': 't', 'dim': 4, 'box': 400.0,
                'entities': [{'type': 'sph', 'r': 30.0, 'count': 20}],
                'target': {'type': 'cond',
                           'faces': {'A': ['x-'], 'B': ['x+']}},
                'mc': {'n': 500}}
        st, body = self.req('POST', '/api/run', {'spec': spec})
        self.assertEqual(st, 400)

    def test_run_rejects_unsupported_target(self):
        spec = {'name': 't', 'dim': 3, 'box': 400.0, 'periodic': [1, 2],
                'entities': [{'type': 'sph', 'r': 30.0, 'count': 20}],
                'target': {'type': 'linear_regression'}, 'mc': {'n': 500}}
        st, body = self.req('POST', '/api/run', {'spec': spec})
        self.assertEqual(st, 400)

    # ---------- run 成功 → 轮询 → 结果 ----------
    def test_run_full_flow(self):
        spec = {'name': 'web测试-单点导通', 'dim': 3, 'box': 400.0,
                'periodic': [1, 2],
                'entities': [{'type': 'sph', 'r': 30.0, 'count': 50}],
                'target': {'type': 'cond',
                           'faces': {'A': ['x-'], 'B': ['x+']}},
                'mc': {'n': 500, 'seed': 20260816}}
        st, body = self.req('POST', '/api/run', {'spec': spec})
        self.assertEqual(st, 200)
        self.assertTrue(body['ok'])
        job_id = body['job_id']
        self.assertEqual(body['n_mc'], 500)
        # 规范化后的 spec 应回显
        self.assertEqual(body['spec']['mc']['n'], 500)

        final = self.wait_job(job_id)
        self.assertEqual(final['status'], 'done', final.get('error'))
        r = final['result']
        self.assertEqual(r['n_mc'], 500)
        self.assertEqual(r['seed'], 20260816)
        self.assertEqual(r['engine'], 'generic_kernel.py')
        result = r['result']
        self.assertEqual(len(result['points']), 1)
        pt = result['points'][0]
        self.assertEqual(pt['stats']['kind'], 'binary')
        self.assertEqual(pt['stats']['n_mc'], 500)
        self.assertTrue(0.0 <= pt['stats']['p_hat'] <= 1.0)
        self.assertEqual(len(pt['stats']['ci95']), 2)
        self.assertIn('elapsed_sec', r)
        self.assertIn('job_dir', r)

    def test_run_grid_flow(self):
        spec = {'name': 'web测试-网格', 'dim': 3, 'box': 400.0,
                'periodic': [1, 2],
                'entities': [{'type': 'sph', 'r': 30.0, 'frac': 0.3}],
                'grid': {'var': 'phi', 'values': [0.3, 0.45], 'entity': 0},
                'target': {'type': 'cond',
                           'faces': {'A': ['x-'], 'B': ['x+']}},
                'mc': {'n': 500, 'seed': 20260816}}
        st, body = self.req('POST', '/api/run', {'spec': spec})
        self.assertEqual(st, 200)
        final = self.wait_job(body['job_id'])
        self.assertEqual(final['status'], 'done', final.get('error'))
        result = final['result']['result']
        self.assertEqual(len(result['points']), 2)
        self.assertEqual(result['points'][0]['x'], 0.3)
        self.assertEqual(result['points'][1]['x'], 0.45)
        self.assertIn('threshold', result)

    def test_report_saturation_render(self):
        """回归：p_hat=0/1（全未命中/全命中）时 Wilson CI 端点浮点越界，
        report.render_png 的 errorbar 曾报 'yerr must not contain negative
        values'（ci95 上界 0.9999999999999999 < 1.0）。"""
        import tempfile
        import report as report_mod
        r = web_app.gk.run_solver({
            'name': '饱和回归', 'dim': 3, 'box': 400.0, 'periodic': [1, 2],
            'entities': [{'type': 'seg', 'r': 15.0, 'frac': 0.15,
                          'len': 300.0}],
            'grid': {'var': 'phi', 'values': [0.05, 0.1, 0.15, 0.2],
                     'entity': 0},
            'target': {'type': 'cond',
                       'faces': {'A': ['x-'], 'B': ['x+']}},
            'mc': {'n': 500, 'seed': 20260816}})
        # 断言确实覆盖到饱和档（p_hat=1.0 或 0.0）
        self.assertTrue(any(p['stats']['p_hat'] in (0.0, 1.0)
                            for p in r['points']))
        d = tempfile.mkdtemp()
        files = report_mod.write_report(r, d)
        self.assertEqual(len(files), 2)
        self.assertTrue(os.path.isfile(files[0]))
        self.assertTrue(os.path.isfile(files[1]))

    def test_job_not_found(self):
        st, body = self.req('GET', '/api/job/doesnotexist')
        self.assertEqual(st, 404)
        self.assertIn('不存在', body['error'])

    # ---------- 产物下载 ----------
    def test_run_files_download(self):
        spec = {'name': 'web测试-下载', 'dim': 3, 'box': 400.0,
                'periodic': [1, 2],
                'entities': [{'type': 'sph', 'r': 30.0, 'count': 30}],
                'target': {'type': 'coverage', 'K': 100},
                'mc': {'n': 500, 'seed': 20260816}}
        st, body = self.req('POST', '/api/run', {'spec': spec})
        final = self.wait_job(body['job_id'])
        self.assertEqual(final['status'], 'done', final.get('error'))
        job_id = body['job_id']
        files = final['result']['files']
        self.assertIn('result.json', files)
        self.assertTrue(any(f.endswith('_report.txt') for f in files))
        # result.json 可下载
        st, raw = self.req('GET', '/api/job/%s/file?name=result.json' % job_id)
        self.assertEqual(st, 200)
        self.assertIsInstance(raw, dict)
        self.assertIn('result', raw)
        # 非法文件名
        st, raw = self.req('GET', '/api/job/%s/file?name=evil.sh' % job_id)
        self.assertEqual(st, 400)


if __name__ == '__main__':
    unittest.main(verbosity=2)
