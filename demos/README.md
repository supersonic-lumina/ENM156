# Demos

| Demo | What it shows | Needs |
|-|-|-|
| [Live demo](../src/live_demo.py) | One model denoises your microphone, heard through headphones, or a recording | Linux with the repository set up ([README](../README.md)) |
| [Web demo](web/) | An SNN and a conventional model side by side in the browser, with noise you mix in and each model's estimated energy | Docker |

## Live demo

```
.venv/bin/python src/live_demo.py runs/default/model.pt
```

`--help` lists the options, and the docstring at the top of `src/live_demo.py` explains the keys.

## Web demo

```
docker run -p 127.0.0.1:8000:8000 -v ./models:/models ghcr.io/supersonic-lumina/enm156-demo
```

`./models` is a folder of your own checkpoints to choose from. Then open http://localhost:8000. [web/README.md](web/README.md) explains the page and the options.
