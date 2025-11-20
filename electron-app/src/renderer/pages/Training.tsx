import { useState } from 'react';
import { Play, Pause, Settings, Upload } from 'lucide-react';

export default function Training() {
  const [isTraining, setIsTraining] = useState(false);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold mb-2">Training Manager</h1>
          <p className="text-muted-foreground">
            Train and fine-tune YOLOv11 models for League of Legends detection
          </p>
        </div>
        <button className="px-4 py-2 bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 transition-colors flex items-center space-x-2">
          <Upload className="w-4 h-4" />
          <span>Import Dataset</span>
        </button>
      </div>

      {/* Training Configuration */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Configuration Card */}
        <div className="glass rounded-xl p-6">
          <div className="flex items-center justify-between mb-6">
            <h2 className="text-xl font-semibold">Configuration</h2>
            <Settings className="w-5 h-5 text-muted-foreground" />
          </div>

          <div className="space-y-4">
            <div>
              <label className="block text-sm font-medium mb-2">Model Type</label>
              <select className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary">
                <option>YOLOv11n (Nano)</option>
                <option>YOLOv11s (Small)</option>
                <option>YOLOv11m (Medium)</option>
                <option>YOLOv11l (Large)</option>
                <option selected>YOLOv11x (Extra Large)</option>
              </select>
            </div>

            <div>
              <label className="block text-sm font-medium mb-2">Dataset</label>
              <select className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary">
                <option>League Minimap 100K</option>
                <option>Custom Dataset 1</option>
                <option>Custom Dataset 2</option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-sm font-medium mb-2">Epochs</label>
                <input
                  type="number"
                  defaultValue={100}
                  className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary"
                />
              </div>
              <div>
                <label className="block text-sm font-medium mb-2">Batch Size</label>
                <input
                  type="number"
                  defaultValue={16}
                  className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-sm font-medium mb-2">Learning Rate</label>
                <input
                  type="number"
                  step="0.0001"
                  defaultValue={0.001}
                  className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary"
                />
              </div>
              <div>
                <label className="block text-sm font-medium mb-2">Image Size</label>
                <input
                  type="number"
                  defaultValue={1280}
                  className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary"
                />
              </div>
            </div>

            <div className="flex items-center space-x-2">
              <input
                type="checkbox"
                id="augmentation"
                defaultChecked
                className="w-4 h-4 rounded border-border"
              />
              <label htmlFor="augmentation" className="text-sm">
                Enable Data Augmentation
              </label>
            </div>

            <button
              onClick={() => setIsTraining(!isTraining)}
              className="w-full px-4 py-3 bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 transition-colors flex items-center justify-center space-x-2 font-medium"
            >
              {isTraining ? (
                <>
                  <Pause className="w-5 h-5" />
                  <span>Pause Training</span>
                </>
              ) : (
                <>
                  <Play className="w-5 h-5" />
                  <span>Start Training</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Training Progress Card */}
        <div className="glass rounded-xl p-6">
          <h2 className="text-xl font-semibold mb-6">Training Progress</h2>

          {isTraining ? (
            <div className="space-y-6">
              <div>
                <div className="flex justify-between text-sm mb-2">
                  <span>Epoch 47 / 100</span>
                  <span>47%</span>
                </div>
                <div className="w-full h-2 bg-secondary rounded-full overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-primary to-accent transition-all"
                    style={{ width: '47%' }}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div className="p-4 bg-secondary/50 rounded-lg">
                  <p className="text-sm text-muted-foreground mb-1">Train Loss</p>
                  <p className="text-2xl font-bold">0.0234</p>
                </div>
                <div className="p-4 bg-secondary/50 rounded-lg">
                  <p className="text-sm text-muted-foreground mb-1">Val Loss</p>
                  <p className="text-2xl font-bold">0.0312</p>
                </div>
                <div className="p-4 bg-secondary/50 rounded-lg">
                  <p className="text-sm text-muted-foreground mb-1">mAP@0.5</p>
                  <p className="text-2xl font-bold">0.847</p>
                </div>
                <div className="p-4 bg-secondary/50 rounded-lg">
                  <p className="text-sm text-muted-foreground mb-1">GPU Memory</p>
                  <p className="text-2xl font-bold">12.4 GB</p>
                </div>
              </div>

              <div className="p-4 bg-secondary/50 rounded-lg">
                <p className="text-sm text-muted-foreground mb-2">Estimated Time Remaining</p>
                <p className="text-lg font-semibold">~2.5 hours</p>
              </div>
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center py-12 text-center">
              <Play className="w-16 h-16 text-muted-foreground mb-4" />
              <p className="text-muted-foreground">
                Configure your training parameters and click "Start Training"
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Training History */}
      <div className="glass rounded-xl p-6">
        <h2 className="text-xl font-semibold mb-4">Training History</h2>
        <div className="text-center py-8 text-muted-foreground">
          No training jobs yet. Start your first training session above!
        </div>
      </div>
    </div>
  );
}
