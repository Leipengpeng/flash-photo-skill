const { minify } = require("terser");

async function compactScript(source) {
  const result = await minify(source, {
    toplevel: true,
    compress: { passes: 2 },
    mangle: true,
    sourceMap: false,
    format: { comments: false, inline_script: true }
  });
  return result.code;
}

module.exports = { compactScript };
