// Ships assets/scratch.pte as a native resource instead of a Metro asset. Metro reads every asset
// into a string, and Node strings stop at 512 MB, so a model this size cannot go through the bundler.
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const { IOSConfig, withDangerousMod, withXcodeProject } = require('expo/config-plugins');

const MODEL = 'assets/scratch.pte';

const checked = new Map();

function sha256(file) {
  const hash = crypto.createHash('sha256');
  const buffer = Buffer.alloc(16 * 1024 * 1024);
  const fd = fs.openSync(file, 'r');
  try {
    let read;
    while ((read = fs.readSync(fd, buffer, 0, buffer.length, null)) > 0) hash.update(buffer.subarray(0, read));
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest('hex');
}

// The app reads the model's shape from src/llm/manifest.json, so the bundled program must be the one
// that manifest describes. A stale scratch.pte (an older, smaller model) would build fine and then
// fail or misbehave on the phone, so a mismatch stops the build.
function verify(projectRoot, file) {
  if (checked.has(file)) return;
  const manifest = JSON.parse(fs.readFileSync(path.join(projectRoot, 'src/llm/manifest.json'), 'utf8'));
  const expected = manifest.files['scratch.pte'];
  const model = `${(manifest.paramCount / 1e6).toFixed(0)}M, ${manifest.trained?.checkpoint ?? 'unknown checkpoint'}`;
  const size = fs.statSync(file).size;
  if (size !== expected.bytes || sha256(file) !== expected.sha256) {
    throw new Error(
      `${MODEL} is not the model in src/llm/manifest.json (${model}): it is ${size} bytes, expected ${expected.bytes} ` +
        `with sha256 ${expected.sha256.slice(0, 12)}. Run npm run model:pull or npm run model:export, then prebuild again.`,
    );
  }
  checked.set(file, true);
  console.log(`${MODEL} matches the manifest (${model})`);
}

function modelPath(projectRoot) {
  const file = path.join(projectRoot, MODEL);
  if (fs.existsSync(file)) {
    verify(projectRoot, file);
    return file;
  }
  console.warn(`${MODEL} is missing; run npm run model:pull or npm run model:export, then prebuild again.`);
  return null;
}

function withModelIos(config) {
  return withXcodeProject(config, (config) => {
    const file = modelPath(config.modRequest.projectRoot);
    if (!file) return config;
    const project = config.modResults;
    IOSConfig.XcodeUtils.ensureGroupRecursively(project, 'Resources');
    IOSConfig.XcodeUtils.addResourceFileToGroup({
      filepath: path.relative(config.modRequest.platformProjectRoot, file),
      groupName: 'Resources',
      project,
      isBuildFile: true,
    });
    return config;
  });
}

function withModelAndroid(config) {
  return withDangerousMod(config, [
    'android',
    (config) => {
      const file = modelPath(config.modRequest.projectRoot);
      if (!file) return config;
      const dir = path.join(config.modRequest.platformProjectRoot, 'app/src/main/assets');
      fs.mkdirSync(dir, { recursive: true });
      fs.copyFileSync(file, path.join(dir, path.basename(file)));
      return config;
    },
  ]);
}

module.exports = (config) => withModelAndroid(withModelIos(config));
