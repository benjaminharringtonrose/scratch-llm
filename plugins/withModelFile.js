// Ships assets/scratch.pte as a native resource instead of a Metro asset. Metro reads every asset
// into a string, and Node strings stop at 512 MB, so a model this size cannot go through the bundler.
const fs = require('fs');
const path = require('path');
const { IOSConfig, withDangerousMod, withXcodeProject } = require('expo/config-plugins');

const MODEL = 'assets/scratch.pte';

function modelPath(projectRoot) {
  const file = path.join(projectRoot, MODEL);
  if (fs.existsSync(file)) return file;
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
