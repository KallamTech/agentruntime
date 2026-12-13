(function () {
  var std = globalThis.std;
  var os = globalThis.os;
  var strip = globalThis.__strip;
  delete globalThis.std;
  delete globalThis.os;
  delete globalThis.bjson;
  delete globalThis.__strip;
  delete globalThis.scriptArgs;
  delete globalThis.execArgv;
  delete globalThis.argv0;
  globalThis.setTimeout = os.setTimeout;
  globalThis.clearTimeout = os.clearTimeout;
  function load(name, binary) {
    name = String(name);
    var plain = name !== "" && name !== "." && name !== ".." && name.indexOf("/") < 0 && name.indexOf("\0") < 0;
    var data = plain ? std.loadFile("/input/" + name, { binary: binary }) : null;
    if (data === null) throw new Error("No input file " + name);
    return data;
  }
  globalThis.input = Object.freeze({
    list: function () {
      var found = os.readdir("/input");
      return found[1]
        ? []
        : found[0]
            .filter(function (name) {
              return name !== "." && name !== "..";
            })
            .sort();
    },
    text: function (name) {
      return load(name, false);
    },
    bytes: function (name) {
      return load(name, true);
    },
  });
  function fail(error, trace) {
    var text = error instanceof Error ? error.name + ": " + error.message : String(error);
    if (trace && error instanceof Error && error.stack) {
      var lines = String(error.stack).split("\n");
      for (var i = 0; i < lines.length; i++) {
        if (lines[i].indexOf("at evalScript (native)") >= 0 || lines[i].trim() === "") break;
        text += "\n" + lines[i];
      }
    }
    std.out.flush();
    std.err.puts(text + "\n");
    std.exit(1);
  }
  var code = std.in.readAsString();
  if (strip) {
    try {
      code = strip(code);
    } catch (error) {
      fail(error, false);
    }
  }
  var run;
  try {
    run = std.evalScript(code, { async: true });
  } catch (error) {
    fail(error, true);
  }
  run.then(
    function () {},
    function (error) {
      fail(error, true);
    },
  );
})();
