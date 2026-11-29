{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = [
    pkgs.cmake
    pkgs.gcc
    pkgs.pkg-config
    pkgs.git
    (pkgs.python3.withPackages (ps: with ps; [
      torch
      transformers
      accelerate
      safetensors
      numpy
      scipy
      pytest
      pyyaml
    ]))
  ];

  shellHook = ''
    export PYTHONPATH="${toString ./.}:$PYTHONPATH"
  '';
}
