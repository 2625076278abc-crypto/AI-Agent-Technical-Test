import unittest
from sentiment_classifier import SentimentClassifier
from optimizer import run_optimization

class TestProject(unittest.TestCase):
    def test_probability_calculation(self):
        # 测试概率计算是否返回数值
        classifier = SentimentClassifier()
        classifier.train([{"text": "happy", "label": "Happy"}])
        _, scores = classifier.predict("happy")
        self.assertIn('Happy', scores)

    def test_optimizer_convergence(self):
        # 测试优化器是否能收敛到 3 附近
        x, _, _ = run_optimization()
        self.assertAlmostEqual(x, 3.0, places=2)

if __name__ == '__main__':
    unittest.main()