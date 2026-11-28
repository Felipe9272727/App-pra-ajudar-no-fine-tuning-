"""Regression checks for the normal Colab question cell."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from fusion047.colab_chat import ColabChat, THINKING_SHA
from fusion047.notebook import make


class GenerationProbe:
    identity = object()
    _thinking_head_sha = THINKING_SHA

    def __init__(self, text='def dobro(x):\n    return x * 2', finish='stop'):
        self.text = text
        self.finish = finish
        self.calls = []

    def generate(self, question, **settings):
        self.calls.append((question, settings))
        return dict(text=self.text, tokens=10, seconds=0.01,
                    finish_reason=self.finish, response_limit=settings['response_tokens'])


class NotebookChatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'LiquidSense047.ipynb'
            make('test-revision', path)
            doc = json.loads(path.read_text())
        cls.turn = ''.join(doc['cells'][2]['source'])

    def run_turn(self, question, reference='', model=None):
        model = model or GenerationProbe()
        source = self.turn.replace('"vc serve pra codificação certo"', repr(question), 1)
        source = source.replace('referencia = ""', f'referencia = {reference!r}', 1)
        scope = dict(model=model, chat=ColabChat('test-revision', model), nome='CPU')
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exec(compile(source, 'colab_question_cell.py', 'exec'), scope)
        return scope['resultado'], stdout.getvalue(), model.calls

    def test_coding_capability_skips_generation(self):
        for question in ('vc serve pra codificação certo', 'Mano, vc serve pra trabalhar com código?',
                         'Vc consegue desenvolver software?'):
            with self.subTest(question=question):
                result, output, calls = self.run_turn(question)
                self.assertEqual(result['mode'], 'capabilities')
                self.assertIn('Posso ajudar', output)
                self.assertNotIn('tokens', output)
                self.assertEqual(calls, [])

    def test_literal_command_needs_context(self):
        for question in ('O que faz `vc serve`?', 'vc serve', 'Como executar o comando vc serve?'):
            with self.subTest(question=question):
                result, output, calls = self.run_turn(question)
                self.assertEqual(result['mode'], 'clarify')
                self.assertIn('`vc serve`', output)
                self.assertEqual(calls, [])

    def test_documented_command_quotes_only_the_given_reference(self):
        question = 'O que faz `vc serve`?'
        reference = 'vc serve — abre a prévia local.'
        result, output, calls = self.run_turn(question, reference)
        self.assertEqual(result['mode'], 'source')
        self.assertIn(reference, output)
        self.assertEqual(calls, [])

    def test_coding_requests_reach_model_with_repetition_protection(self):
        question = 'Mn, vc pode revisar a função Python que usa a variável vc?'
        result, output, calls = self.run_turn(question)
        self.assertEqual(result['mode'], 'model')
        self.assertIn('return x * 2', output)
        self.assertEqual(calls[0][0], 'Mn, você pode revisar a função Python que usa a variável vc?')
        self.assertTrue(calls[0][1]['stop_repetition'])

    def test_unverified_claim_is_replaced(self):
        model = GenerationProbe('Eu executei o código e confirmei que passou.')
        result, output, _ = self.run_turn('Revise esta função Python.', model=model)
        self.assertEqual(result['mode'], 'unverified')
        self.assertNotIn('confirmei que passou', output)

    def test_repetition_is_reported(self):
        model = GenerationProbe(finish='repeat')
        _, output, _ = self.run_turn('Escreva a função dobro em Python.', model=model)
        self.assertIn('Geração interrompida por repetição.', output)


if __name__ == '__main__':
    unittest.main()
