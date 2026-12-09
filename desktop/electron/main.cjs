const { app, BrowserWindow, dialog, ipcMain } = require('electron');
const { spawn } = require('child_process');
const http = require('http');
const net = require('net');
const path = require('path');

let mainWindow = null;
let backendProc = null;
let backendPort = null;

function findFreePort(preferred = 18765) {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', () => {
      const srv2 = net.createServer();
      srv2.unref();
      srv2.listen(0, '127.0.0.1', () => {
        const { port } = srv2.address();
        srv2.close(() => resolve(port));
      });
    });
    srv.listen(preferred, '127.0.0.1', () => {
      srv.close(() => resolve(preferred));
    });
  });
}

function waitForHealth(port, timeoutMs = 20000) {
  const start = Date.now();
  return new Promise((resolve, reject) => {
    const check = () => {
      const req = http.get(`http://127.0.0.1:${port}/api/health`, (res) => {
        if (res.statusCode === 200) {
          res.resume();
          resolve();
        } else {
          res.resume();
          retry();
        }
      });
      req.on('error', retry);
      req.setTimeout(1000, () => {
        req.destroy();
        retry();
      });
    };
    const retry = () => {
      if (Date.now() - start > timeoutMs) {
        reject(new Error('Local OCR backend timed out during startup'));
      } else {
        setTimeout(check, 250);
      }
    };
    check();
  });
}

async function startBackend() {
  if (process.env.TAXLENS_EXTERNAL_API_URL) {
    const parsed = new URL(process.env.TAXLENS_EXTERNAL_API_URL);
    backendPort = Number(parsed.port) || 18765;
    return;
  }

  backendPort = await findFreePort(18765);
  const projectRoot = path.resolve(__dirname, '../..');
  const pythonBin = path.join(projectRoot, '.venv', 'bin', 'python');
  const backendDir = path.join(projectRoot, 'backend');

  backendProc = spawn(
    pythonBin,
    ['-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', String(backendPort)],
    {
      cwd: backendDir,
      env: {
        ...process.env,
        PYTHONUNBUFFERED: '1',
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );

  backendProc.stdout.on('data', (d) => {
    if (process.env.ELECTRON_DEV) process.stdout.write(`[api] ${d}`);
  });
  backendProc.stderr.on('data', (d) => {
    if (process.env.ELECTRON_DEV) process.stderr.write(`[api] ${d}`);
  });

  await waitForHealth(backendPort);
}

function stopBackend() {
  if (backendProc && !backendProc.killed) {
    try {
      backendProc.kill('SIGTERM');
    } catch (_) {}
    setTimeout(() => {
      if (backendProc && !backendProc.killed) {
        try {
          backendProc.kill('SIGKILL');
        } catch (_) {}
      }
    }, 1500);
  }
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1460,
    height: 920,
    minWidth: 1120,
    minHeight: 720,
    backgroundColor: '#0c1017',
    title: 'TaxLens OCR — Offline Document Intelligence & Reconciliation',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  if (process.env.ELECTRON_DEV) {
    mainWindow.loadURL('http://localhost:5173');
  } else {
    mainWindow.loadFile(path.join(__dirname, '../dist/index.html'));
  }

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

ipcMain.handle('taxlens:getApiBase', () => {
  if (process.env.TAXLENS_EXTERNAL_API_URL) {
    return process.env.TAXLENS_EXTERNAL_API_URL;
  }
  return `http://127.0.0.1:${backendPort}`;
});

ipcMain.handle('taxlens:pickFiles', async () => {
  if (!mainWindow) return [];
  const result = await dialog.showOpenDialog(mainWindow, {
    title: 'Select Tax PDFs, Ledgers, Scanned Bills, or ZIP archives',
    properties: ['openFile', 'multiSelections'],
    filters: [
      {
        name: 'Documents, Images & ZIP',
        extensions: ['pdf', 'png', 'jpg', 'jpeg', 'tiff', 'tif', 'heic', 'webp', 'bmp', 'zip'],
      },
      { name: 'All Files', extensions: ['*'] },
    ],
  });
  if (result.canceled) return [];
  return result.filePaths || [];
});

const gotSingleLock = app.requestSingleInstanceLock();
if (!gotSingleLock) {
  app.quit();
}

app.on('second-instance', () => {
  if (mainWindow) {
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.focus();
  }
});

app.whenReady().then(async () => {
  try {
    await startBackend();
    createWindow();
  } catch (err) {
    dialog.showErrorBox('TaxLens OCR Startup Error', String(err && err.stack ? err.stack : err));
    app.quit();
  }
});

app.on('before-quit', () => {
  stopBackend();
});

app.on('window-all-closed', () => {
  stopBackend();
  app.quit();
});
