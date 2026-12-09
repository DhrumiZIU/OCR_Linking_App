const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('taxlensDesktop', {
  isElectron: true,
  getApiBase: () => ipcRenderer.invoke('taxlens:getApiBase'),
  pickFiles: () => ipcRenderer.invoke('taxlens:pickFiles'),
});
