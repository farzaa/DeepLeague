import { Upload, Play, Video, Image, Youtube } from 'lucide-react';

export default function Inference() {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-3xl font-bold mb-2">Inference Engine</h1>
        <p className="text-muted-foreground">
          Analyze League of Legends VODs with trained models
        </p>
      </div>

      {/* Input Source Selection */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <button className="glass rounded-xl p-6 hover:bg-card/70 transition-all text-left group">
          <Video className="w-10 h-10 text-blue-500 mb-4 group-hover:scale-110 transition-transform" />
          <h3 className="text-lg font-semibold mb-2">Local Video</h3>
          <p className="text-sm text-muted-foreground">
            Upload and analyze MP4, AVI, or MKV files
          </p>
        </button>

        <button className="glass rounded-xl p-6 hover:bg-card/70 transition-all text-left group">
          <Youtube className="w-10 h-10 text-red-500 mb-4 group-hover:scale-110 transition-transform" />
          <h3 className="text-lg font-semibold mb-2">YouTube URL</h3>
          <p className="text-sm text-muted-foreground">
            Download and analyze from YouTube
          </p>
        </button>

        <button className="glass rounded-xl p-6 hover:bg-card/70 transition-all text-left group">
          <Image className="w-10 h-10 text-green-500 mb-4 group-hover:scale-110 transition-transform" />
          <h3 className="text-lg font-semibold mb-2">Image Sequence</h3>
          <p className="text-sm text-muted-foreground">
            Analyze a folder of images
          </p>
        </button>
      </div>

      {/* Inference Configuration */}
      <div className="glass rounded-xl p-6">
        <h2 className="text-xl font-semibold mb-6">Configuration</h2>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="space-y-4">
            <div>
              <label className="block text-sm font-medium mb-2">Model</label>
              <select className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary">
                <option>YOLOv11x League Detector (mAP: 89.4%)</option>
                <option>YOLOv11m Minimap Tracker (mAP: 84.2%)</option>
                <option>YOLOv11l Ward Detector (mAP: 82.3%)</option>
              </select>
            </div>

            <div>
              <label className="block text-sm font-medium mb-2">Source File</label>
              <div className="flex space-x-2">
                <input
                  type="text"
                  placeholder="Select a video file or enter YouTube URL"
                  className="flex-1 px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary"
                />
                <button className="px-4 py-2 bg-secondary border border-border rounded-lg hover:bg-secondary/70 transition-colors">
                  <Upload className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-sm font-medium mb-2">
                  Confidence Threshold
                </label>
                <input
                  type="number"
                  step="0.05"
                  defaultValue={0.45}
                  min={0}
                  max={1}
                  className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary"
                />
              </div>
              <div>
                <label className="block text-sm font-medium mb-2">IOU Threshold</label>
                <input
                  type="number"
                  step="0.05"
                  defaultValue={0.45}
                  min={0}
                  max={1}
                  className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary"
                />
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="save-video"
                  defaultChecked
                  className="w-4 h-4 rounded border-border"
                />
                <label htmlFor="save-video" className="text-sm">
                  Save annotated video
                </label>
              </div>
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="save-json"
                  defaultChecked
                  className="w-4 h-4 rounded border-border"
                />
                <label htmlFor="save-json" className="text-sm">
                  Export JSON results
                </label>
              </div>
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="tracking"
                  className="w-4 h-4 rounded border-border"
                />
                <label htmlFor="tracking" className="text-sm">
                  Enable object tracking
                </label>
              </div>
            </div>
          </div>

          <div className="flex flex-col items-center justify-center border-2 border-dashed border-border rounded-lg p-8">
            <Upload className="w-16 h-16 text-muted-foreground mb-4" />
            <p className="text-center text-muted-foreground mb-4">
              Drag and drop a video file here, or click to browse
            </p>
            <button className="px-6 py-2 bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 transition-colors">
              Select File
            </button>
          </div>
        </div>

        <div className="mt-6 flex justify-end">
          <button className="px-6 py-3 bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 transition-colors flex items-center space-x-2 font-medium">
            <Play className="w-5 h-5" />
            <span>Start Inference</span>
          </button>
        </div>
      </div>

      {/* Recent Inference Jobs */}
      <div className="glass rounded-xl p-6">
        <h2 className="text-xl font-semibold mb-4">Recent Jobs</h2>
        <div className="text-center py-8 text-muted-foreground">
          No inference jobs yet. Start analyzing VODs above!
        </div>
      </div>
    </div>
  );
}
